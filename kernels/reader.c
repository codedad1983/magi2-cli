// Many direct reads at once, without Python's lock. Built by kernels/build.sh, or by the pack itself with gcc if the ready library does not load.
// A fixed crew of threads works through the pieces of one job (one head) after the other. When the last pieces of a job are on their way, the
// free threads already start on the next one, so the SSD always has a full queue. The crew sleeps between clips and lives as long as the program.
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
typedef struct job { const int *fds; long n, next, left; const int64_t *at, *size; char *const *to; int bad; struct job *after; } job;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t more = PTHREAD_COND_INITIALIZER, finished = PTHREAD_COND_INITIALIZER;
static job *first, *last;
static int crew;
static void *work(void *unused) {
    pthread_mutex_lock(&lock);
    for (;;) {
        while (!first) pthread_cond_wait(&more, &lock);
        job *j = first;
        long i = j->next++;
        if (j->next == j->n) { first = j->after; if (!first) last = 0; }
        pthread_mutex_unlock(&lock);
        int bad = 0;
        for (int64_t done = 0; done < j->size[i];) {
            // the experts may be in several files: the number of the file stands above the 40 bits of the place in it
            ssize_t got = pread(j->fds[j->at[i] >> 40], j->to[i] + done, j->size[i] - done, (j->at[i] & ((1ll << 40) - 1)) + done);
            if (got <= 0) { bad = 1; break; }
            done += got;
        }
        pthread_mutex_lock(&lock);
        j->bad |= bad;
        if (--j->left == 0) pthread_cond_broadcast(&finished);
    }
    return 0;
}
// The four lists and the memory must stay alive until wait_for() returns. Returns 0 if there is nothing to do, and -1 if it could not start.
void *submit(const int *fds, long n, const int64_t *at, const int64_t *size, char *const *to, int threads) {
    if (!n) return 0;
    job *j = calloc(1, sizeof(job));
    if (!j) return (void *)-1;
    j->fds = fds; j->n = j->left = n; j->at = at; j->size = size; j->to = to;
    pthread_mutex_lock(&lock);
    for (pthread_t t; crew < threads; crew++) {
        if (pthread_create(&t, 0, work, 0)) break;
        pthread_detach(t);
    }
    if (!crew) { pthread_mutex_unlock(&lock); free(j); return (void *)-1; }
    if (last) last->after = j; else first = j;
    last = j;
    pthread_cond_broadcast(&more);
    pthread_mutex_unlock(&lock);
    return j;
}
// Once per job. 0 if every piece was read.
int wait_for(void *p) {
    job *j = p;
    if (!j) return 0;
    if (p == (void *)-1) return 1;
    pthread_mutex_lock(&lock);
    while (j->left) pthread_cond_wait(&finished, &lock);
    int bad = j->bad;
    pthread_mutex_unlock(&lock);
    free(j);
    return bad;
}
