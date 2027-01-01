#!/bin/sh
# Builds the compiled parts again: kernels/build.sh [path of nvcc]. Only needed after a change of the sources here.
# Needs Linux, gcc, mingw-w64 for the Windows library, PyTorch with Triton, and the CUDA toolkit 12.8 or newer (it must know the RTX 50 cards, sm_120).
set -e
cd "$(dirname "$0")"
NVCC=${1:-nvcc}
gcc -O2 -shared -fPIC -pthread reader.c -o ../engine/reader.so
x86_64-w64-mingw32-gcc -O2 -shared -static-libgcc -s reader.c -o ../engine/reader.dll
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_120 -use_fast_math attn.cu -o ../engine/attn.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 mix.cu -o ../engine/mix.cubin
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_120 -use_fast_math part.cu -o ../engine/part.cubin
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_120 -use_fast_math part512.cu -o ../engine/part512.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 -use_fast_math -DVEC -DTMA -DSHARES experts7.cu -o ../engine/shares.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 -use_fast_math wan_vae.cu -o ../engine/wan_vae.cubin
for a in 80 86 89; do "$NVCC" -cubin -O3 -std=c++17 -arch=sm_$a -use_fast_math wan_vae.cu -o ../engine/wan_vae.sm$a.cubin; done
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 stream_int10.cu -o ../engine/stream_int10.cubin
for a in 80 86 89; do "$NVCC" -cubin -O3 -std=c++17 -arch=sm_$a stream_int10.cu -o ../engine/stream_int10.sm$a.cubin; done
# Mamad-Attn, RTX 50
for n in pick table units; do "$NVCC" -cubin -O3 -std=c++20 -arch=sm_120 -use_fast_math mamad_$n.cu -o ../engine/mamad_$n.cubin; done
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 -use_fast_math mamad_sort.cu -o ../engine/mamad_sort.cubin
# near for RTX 50 goes through the code for RTX 40: about 10% faster than built directly, with the same results
"$NVCC" -ptx -O3 -std=c++20 -arch=sm_89 -use_fast_math mamad_near.cu -o mamad_near.ptx
"$(dirname "$(command -v "$NVCC")")/ptxas" -m64 --gpu-name sm_120 -O3 mamad_near.ptx -o ../engine/mamad_near.cubin
rm mamad_near.ptx
# Mamad-Attn 0.7, RTX 50
"$NVCC" -ptx -O3 -std=c++20 -arch=sm_89 -use_fast_math mamad_near7.cu -o mamad_near7.ptx
"$(dirname "$(command -v "$NVCC")")/ptxas" -m64 --gpu-name sm_120 -O3 mamad_near7.ptx -o ../engine/mamad_near7.cubin
rm mamad_near7.ptx
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_120 -use_fast_math mamad_score.cu -o ../engine/mamad_score.cubin
# RTX 30 and 40
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_86 -use_fast_math -DOLDER part.cu -o ../engine/part.sm86.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_86 -use_fast_math attn_older.cu -o ../engine/attn.sm86.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_86 mix.cu -o ../engine/mix.sm86.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 -use_fast_math qtip.cu -o ../engine/qtip.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_86 -use_fast_math qtip.cu -o ../engine/qtip.sm86.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_120 -use_fast_math entropack.cu -o ../engine/entropack.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_86 -use_fast_math entropack.cu -o ../engine/entropack.sm86.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_86 -use_fast_math -DCP16 -DSHARES experts7.cu -o ../engine/shares.sm86.cubin
# Mamad-Attn, RTX 40 and 30
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_89 -use_fast_math mamad_table.cu -o ../engine/mamad_table.sm89.cubin
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_89 -use_fast_math mamad_near.cu -o ../engine/mamad_near.sm89.cubin
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_89 -use_fast_math mamad_pick89.cu -o ../engine/mamad_pick.sm89.cubin
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_86 -use_fast_math mamad_sort.cu -o ../engine/mamad_sort.sm86.cubin
"$NVCC" -cubin -O3 -std=c++20 -arch=sm_86 -use_fast_math mamad_older.cu -o ../engine/mamad.sm86.cubin
# A100: the same sources as for RTX 30
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_80 mix.cu -o ../engine/mix.sm80.cubin
for n in part:-DOLDER:part attn_older::attn qtip::qtip entropack::entropack "experts7:-DCP16 -DSHARES:shares"; do src=${n%%:*}; out=${n##*:}; flags=${n#*:}; flags=${flags%:*}; "$NVCC" -cubin -O3 -std=c++17 -arch=sm_80 -use_fast_math $flags $src.cu -o ../engine/$out.sm80.cubin; done
for n in mamad_sort:mamad_sort mamad_older:mamad; do "$NVCC" -cubin -O3 -std=c++20 -arch=sm_80 -use_fast_math ${n%:*}.cu -o ../engine/${n#*:}.sm80.cubin; done
# H100 and H200: the same sources as for RTX 40
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_90 mix.cu -o ../engine/mix.sm90.cubin
"$NVCC" -cubin -O3 -std=c++17 -arch=sm_90 stream_int10.cu -o ../engine/stream_int10.sm90.cubin
for n in part:-DOLDER:part attn_older::attn qtip::qtip entropack::entropack wan_vae::wan_vae "experts7:-DCP16 -DSHARES:shares"; do src=${n%%:*}; out=${n##*:}; flags=${n#*:}; flags=${flags%:*}; "$NVCC" -cubin -O3 -std=c++17 -arch=sm_90 -use_fast_math $flags $src.cu -o ../engine/$out.sm90.cubin; done
for n in mamad_sort:mamad_sort mamad_table:mamad_table mamad_near:mamad_near mamad_pick89:mamad_pick mamad_older:mamad; do "$NVCC" -cubin -O3 -std=c++20 -arch=sm_90 -use_fast_math ${n%:*}.cu -o ../engine/${n#*:}.sm90.cubin; done
python3 build_experts.py "$NVCC"
python3 build_triton.py "" 120
python3 build_triton.py "" 86
python3 build_triton.py "" 80
python3 build_triton.py "" 90
echo done
