#ifndef LL_SHARED_QPU_H
#define LL_SHARED_QPU_H
#include <stdint.h>
typedef struct SharedQpu SharedQpu;
SharedQpu *ll_sq_create(int dmafd,uint32_t words);
void ll_sq_destroy(SharedQpu *q);
uint32_t ll_sq_grid(uint32_t m,uint32_t n);
int ll_sq_gemm(SharedQpu *q,uint32_t a,uint32_t b,uint32_t c,uint32_t m,uint32_t k,uint32_t n);
int ll_sq_gemm_batch(SharedQpu*q,uint32_t a,uint32_t b,uint32_t c,uint32_t m,uint32_t k,uint32_t n,uint32_t batch);
const char *ll_sq_error(void);
void ll_sq_profile(SharedQpu *q);
#endif
