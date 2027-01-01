// 专家计算的显卡程序，由 cuda.py 在运行时用 NVRTC 编译。
//
// 一批专家的流程：
//   unpack   压缩权重 -> int8（每行一个缩放）
//   rotate   每行做 256 阶 Hadamard 旋转，再量化成 int8（每行一个缩放）
//   gate_up  输入 × 第一层矩阵，当场算完激活函数
//   down     中间结果 × 第二层矩阵
// 矩阵乘用 int8 张量核心（mma.m16n8k32，需要 RTX 30 系或更新）。寄存器排布见 NVIDIA PTX ISA 9.7.14.5.10。

typedef signed char i8;
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
#define FN __device__ __forceinline__

FN u32 shared_address(const void* p) { return (u32)__cvta_generic_to_shared(p); }

FN void load4(u32 (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(shared_address(p)));
}

FN void multiply(int (&c)[4], const u32 (&a)[4], const u32* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

FN void copy16(void* to, const void* from) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(shared_address(to)), "l"(from)); }
FN void copies_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> FN void copies_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

FN u16 to_f16(float v) {
    u16 r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(v));
    return r;
}
FN float from_f16(u16 v) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(v));
    return r;
}
FN u16 to_bf16(float v) {  // 四舍六入五成双
    u32 bits = __float_as_uint(v);
    return (u16)((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
FN float from_bf16(u16 v) { return __uint_as_float((u32)v << 16); }

FN u32 pack(const float* v) {  // 4 个 [-127, 127] 的数 -> 4 个 int8
    return (u32)(__float2int_rn(v[0]) & 255) | (u32)(__float2int_rn(v[1]) & 255) << 8 | (u32)(__float2int_rn(v[2]) & 255) << 16 | (u32)__float2int_rn(v[3]) << 24;
}

// --------------------------------------------------------------------------- 解码

FN float e4m3(u32 b) {
    u32 e = (b >> 3) & 15, m = b & 7;
    return e ? __uint_as_float((e + 120) << 23 | m << 20) : m * (1.0f / 512);
}

// QTIP 2bit：每 4 bit 决定 2 个权重，取值还取决于前面 6 bit。book [1024, 2] 已缩放到最大值为 127。
// 一块 128 个线程算 ROWS 行里各 128 字节（512 个权重）。relative 每 16 字节一个。
extern "C" __global__ void unpack_qtip(const u8* codes, const u8* relative, const float* channel, const float2* book, const float* book_top, int rows, int bytes, u32* out, float* scales) {
    const int ROWS = 16, parts = bytes / 128, groups = bytes / 16, t = threadIdx.x;
    const int at = (blockIdx.x % parts) * 128 + t, first = blockIdx.x / parts * ROWS;
    for (int row = first; row < min(first + ROWS, rows); row++) {
        const u8* rel = relative + (size_t)row * groups;
        u32 top = 0;
        for (int i = 0; i < groups; i++) top = max(top, (u32)rel[i]);
        const float peak = e4m3(top), scale = peak > 0 ? e4m3(rel[at >> 4]) / peak : 0;
        const u8* line = codes + (size_t)row * bytes;
        const u32 now = line[at], before = at ? line[at - 1] : 0, low = now & 15, high = now >> 4;
        const float2 a = book[(before & 3) << 8 | (before >> 4) << 4 | low], b = book[((before >> 4) & 3) << 8 | low << 4 | high];
        const float v[4] = {a.x * scale, a.y * scale, b.x * scale, b.y * scale};
        out[(size_t)row * bytes + at] = pack(v);
        if (at == 0) scales[row] = peak * channel[row] * (*book_top / 127);
    }
}

// 其他格式：已经展开成 bf16 的矩阵，每行量化成 int8。一块算一行。
extern "C" __global__ void pack_rows(const u16* x, int width, u32* out, float* scales) {
    __shared__ float tops[4];
    const int t = threadIdx.x;
    const size_t row = blockIdx.x;
    x += row * width, out += row * (width / 4);
    float top = 0;
    for (int i = t; i < width; i += 128) top = fmaxf(top, fabsf(from_bf16(x[i])));
    for (int step = 16; step; step >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, step));
    if ((t & 31) == 0) tops[t >> 5] = top;
    __syncthreads();
    for (int i = 0; i < 4; i++) top = fmaxf(top, tops[i]);
    const float up = top > 0 ? 127 / top : 0;
    for (int i = t; i < width / 4; i += 128) {
        float v[4];
        for (int j = 0; j < 4; j++) v[j] = from_bf16(x[4 * i + j]) * up;
        out[i] = pack(v);
    }
    if (t == 0) scales[row] = top * (1.0f / 127);
}

// --------------------------------------------------------------------------- 旋转并量化

FN void hadamard4(float& a, float& b, float& c, float& d) {
    const float sum = a + b + c + d;
    const float x = sum - 2 * d, y = sum - 2 * c, z = sum - 2 * b, w = sum - 2 * a;
    a = x, b = y, c = z, d = w;
}
FN void hadamard16(float* v) {
    for (int i = 0; i < 4; i++) hadamard4(v[i], v[i + 4], v[i + 8], v[i + 12]);
    for (int i = 0; i < 16; i += 4) hadamard4(v[i], v[i + 1], v[i + 2], v[i + 3]);
}

// 一块算一行，每个线程 16 个数。
template <int WIDTH, bool HALF>
FN void rotate_row(const u16* x, u32* out, float* scales) {
    __shared__ float work[WIDTH], tops[WIDTH / 512];
    const int t = threadIdx.x, base = (t >> 4) * 256, i = t & 15;
    const size_t row = blockIdx.x;
    x += row * WIDTH;
    float v[16];
    for (int j = 0; j < 16; j++) v[j] = HALF ? from_f16(x[base + i + 16 * j]) : from_bf16(x[base + i + 16 * j]);
    hadamard16(v);
    for (int j = 0; j < 16; j++) work[base + i + 16 * j] = v[j];
    __syncthreads();
    float top = 0;
    for (int j = 0; j < 16; j++) v[j] = work[base + i * 16 + j];
    hadamard16(v);
    for (int j = 0; j < 16; j++) top = fmaxf(top, fabsf(v[j]));
    for (int step = 16; step; step >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, step));
    if (WIDTH > 512) {
        if ((t & 31) == 0) tops[t >> 5] = top;
        __syncthreads();
        for (int j = 0; j < WIDTH / 512; j++) top = fmaxf(top, tops[j]);
    }
    const float up = top > 0 ? 127 / top : 0;
    for (int j = 0; j < 16; j++) v[j] *= up;
    out += row * (WIDTH / 4) + (base + i * 16) / 4;
    for (int j = 0; j < 4; j++) out[j] = pack(v + 4 * j);
    if (t == 0) scales[row] = top * (1.0f / (127 * 16));
}
extern "C" __global__ void rotate_input(const u16* x, u32* out, float* scales) { rotate_row<512, false>(x, out, scales); }
extern "C" __global__ void rotate_hidden(const u16* x, u32* out, float* scales) { rotate_row<2048, true>(x, out, scales); }

// --------------------------------------------------------------------------- 矩阵乘

const int CHUNK = 64;  // 每次搬 64 列
struct Tile { int expert, start, count, slot; };  // 第几个专家；配对表里从哪一行起、几行（最多 128）；中间结果放哪

// 一块 256 个线程：128 行 × 128 列。每个 warp 算 64 行 × 32 列。
template <int WIDTH>
FN void product(const i8* left, const i8* right, bool busy, int (&sum)[4][4][4]) {
    const int STAGES = 3, CHUNKS = WIDTH / CHUNK;
    __shared__ __align__(16) i8 a[STAGES][128][CHUNK], b[STAGES][128][CHUNK];
    const int t = threadIdx.x, lane = t & 31, line = t >> 1, half = (t & 1) * 32, warp = t >> 5;
    auto fetch = [&](int chunk) {
        const int s = chunk % STAGES;
        for (int i = 0; i < 32; i += 16) {
            if (left) copy16(&a[s][line][half + i], left + chunk * CHUNK + half + i);
            copy16(&b[s][line][half + i], right + chunk * CHUNK + half + i);
        }
        copies_commit();
    };
    for (int i = 0; i < STAGES - 1; i++) fetch(i);
    for (int chunk = 0; chunk < CHUNKS; chunk++) {
        copies_wait<STAGES - 2>();
        __syncthreads();
        if (chunk + STAGES - 1 < CHUNKS) fetch(chunk + STAGES - 1);
        else copies_commit();
        if (!busy) continue;
        const int s = chunk % STAGES, row = (warp >> 2) * 64 + (lane & 15), column = (warp & 3) * 32 + (lane & 7) + (lane >> 4) * 8;
        for (int k = 0; k < CHUNK; k += 32) {
            u32 fa[4][4], fb[2][4];
            for (int m = 0; m < 4; m++) load4(fa[m], &a[s][row + 16 * m][k + (lane >> 4) * 16]);
            for (int n = 0; n < 2; n++) load4(fb[n], &b[s][column + 16 * n][k + ((lane >> 3) & 1) * 16]);
            for (int m = 0; m < 4; m++)
                for (int n = 0; n < 4; n++) multiply(sum[m][n], fa[m], &fb[n >> 1][(n & 1) * 2]);
        }
    }
}

FN float gated(float gate, float up) {  // min(g,7)·sigmoid(1.702·g)·(clamp(u,±7)+1)
    gate = fminf(gate, 7);
    return gate / (1 + __expf(-1.702f * gate)) * (fminf(fmaxf(up, -7), 7) + 1);
}

// 每块 64 个中间单元；同一个 warp 里前 16 列是 gate、后 16 列是对应的 up。
extern "C" __global__ void gate_up(const Tile* tiles, const int* pairs, int top_k, const i8* x, const float* x_scale, const i8* w, const float* w_scale, u16* hidden) {
    const Tile tile = tiles[blockIdx.y];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, line = t >> 1, units = blockIdx.x * 64;
    const int column = units + (line >> 5) * 16 + (line & 15) + ((line >> 4) & 1) * 2048;
    w += (size_t)tile.expert * 4096 * 512, w_scale += (size_t)tile.expert * 4096;
    const int m0 = (warp >> 2) * 64, unit = units + (warp & 3) * 16 + (lane & 3) * 2;
    int sum[4][4][4] = {};
    product<512>(line < tile.count ? x + (size_t)(pairs[tile.start + line] / top_k) * 512 : 0, w + (size_t)column * 512, m0 < tile.count, sum);
    for (int m = 0; m < 4; m++)
        for (int r = 0; r < 2; r++) {
            const int row = m0 + m * 16 + r * 8 + (lane >> 2);
            if (row >= tile.count) continue;
            const float s = x_scale[pairs[tile.start + row] / top_k];
            for (int n = 0; n < 2; n++) {
                const int u = unit + n * 8;
                u32 two = 0;
                for (int c = 0; c < 2; c++)
                    two |= (u32)to_f16(gated(sum[m][n][r * 2 + c] * (s * w_scale[u + c]), sum[m][n + 2][r * 2 + c] * (s * w_scale[u + c + 2048]))) << 16 * c;
                *(u32*)(hidden + (size_t)(tile.slot + row) * 2048 + u) = two;
            }
        }
}

extern "C" __global__ void down(const Tile* tiles, const int* pairs, const i8* h, const float* h_scale, const i8* w, const float* w_scale, u16* results) {
    const Tile tile = tiles[blockIdx.y];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, line = t >> 1, columns = blockIdx.x * 128;
    w += (size_t)tile.expert * 512 * 2048, w_scale += (size_t)tile.expert * 512;
    const int m0 = (warp >> 2) * 64, column = columns + (warp & 3) * 32 + (lane & 3) * 2;
    int sum[4][4][4] = {};
    product<2048>(line < tile.count ? h + (size_t)(tile.slot + line) * 2048 : 0, w + (size_t)(columns + line) * 2048, m0 < tile.count, sum);
    for (int m = 0; m < 4; m++)
        for (int r = 0; r < 2; r++) {
            const int row = m0 + m * 16 + r * 8 + (lane >> 2);
            if (row >= tile.count) continue;
            const float s = h_scale[tile.slot + row];
            u16* line_out = results + (size_t)pairs[tile.start + row] * 512;
            for (int n = 0; n < 4; n++) {
                const int c = column + n * 8;
                *(u32*)(line_out + c) = to_bf16(sum[m][n][r * 2] * (s * w_scale[c])) | (u32)to_bf16(sum[m][n][r * 2 + 1] * (s * w_scale[c + 1])) << 16;
            }
        }
}
