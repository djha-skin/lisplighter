#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
extern int ll_qpu_create(const char*,void**);
extern void ll_qpu_destroy(void*);
extern const char*ll_qpu_last_error(void);
extern int ll_qpu_sgemm(void*,const float*,size_t,const float*,size_t,float*,size_t,uint32_t,uint32_t,uint32_t);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
 if(argc>2)return 2;void*ctx=NULL;if(ll_qpu_create(argc==2?argv[1]:NULL,&ctx)){puts(ll_qpu_last_error());return 1;}
 int s[][3]={{32,16,64},{1,512,4096},{8,512,4096},{1,2048,512},{64,512,512},{64,512,1024},{64,1024,512},{64,64,64}};
 for(unsigned h=0;h<sizeof(s)/sizeof(s[0]);h++){
  unsigned m=s[h][0],k=s[h][1],n=s[h][2];float*a=malloc(m*k*4),*b=malloc(k*n*4),*c=malloc(m*n*4),*r=calloc(m*n,4);
  for(unsigned i=0;i<m*k;i++)a[i]=((int)(i%29)-14)/15.f;
  for(unsigned i=0;i<k*n;i++)b[i]=((int)(i%31)-15)/16.f;
  for(unsigned i=0;i<m;i++)for(unsigned l=0;l<k;l++)for(unsigned j=0;j<n;j++)r[i*n+j]+=a[i*k+l]*b[l*n+j];
  double total=0,maxerr=0;
  for(int t=0;t<4;t++){double start=now();if(ll_qpu_sgemm(ctx,a,m*k,b,k*n,c,m*n,m,k,n)){puts(ll_qpu_last_error());return 1;}if(t)total+=now()-start;
    for(unsigned i=0;i<m*n;i++){double e=fabs(c[i]-r[i]);if(!isfinite(c[i])||e>0.001){fprintf(stderr,"parity failed %d,%d,%d entry %u: %f/%f\n",m,k,n,i,c[i],r[i]);return 3;}if(e>maxerr)maxerr=e;}}
  printf("%u,%u,%u,%.6f s,%.3f GFLOPS,max error %.6g\n",m,k,n,total/3,2.0*m*k*n/(total/3)/1e9,maxerr);fflush(stdout);
  free(a);free(b);free(c);free(r);
 }
 ll_qpu_destroy(ctx);return 0;
}
