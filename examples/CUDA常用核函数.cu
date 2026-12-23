extern "C" __global__ void vadd(const float* a,const float* b,float* c,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) c[i]=a[i]+b[i];
}

extern "C" __global__ void axpy(const float* x,float* y,float alpha,int n){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int step=blockDim.x*gridDim.x;
    for(int i=t;i<n;i+=step) y[i]=alpha*x[i]+y[i];
}

extern "C" __global__ void madd(const float* a,const float* b,float* c,
                                 int h,int w,int ld){
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    int row=blockIdx.y*blockDim.y+threadIdx.y;
    if(col<w && row<h){
        int k=row*ld+col;
        c[k]=a[k]+b[k];
    }
}

extern "C" __global__ void mirror(const float* in,float* out,int sp,int dp,
                                   int x0,int y0,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h) return;
    int from=(y+y0)*sp+x0+(w-1-x);
    out[y*dp+x]=in[from];
}

extern "C" __global__ void tr(const float* a,float* b,int w,int h){
    __shared__ float s[32][33];
    int x=threadIdx.x,y=threadIdx.y;
    int col=blockIdx.x*32+x,row=blockIdx.y*32+y;
    for(int j=0;j<32;j+=8)
        if(col<w && row+j<h) s[y+j][x]=a[(row+j)*w+col];
    __syncthreads();
    int ox=blockIdx.y*32+x,oy=blockIdx.x*32+y;
    for(int j=0;j<32;j+=8)
        if(ox<h && oy+j<w) b[(oy+j)*h+ox]=s[x][y+j];
}

extern "C" __global__ void matmul(const float* a,const float* b,float* c,
                                  int m,int n,int k){
    __shared__ float sa[16][16],sb[16][16];
    int x=threadIdx.x,y=threadIdx.y;
    int r=blockIdx.y*16+y,col=blockIdx.x*16+x;
    float acc=0;
    for(int p=0;p<k;p+=16){
        sa[y][x]=(r<m && p+x<k)?a[r*k+p+x]:0.f;
        sb[y][x]=(p+y<k && col<n)?b[(p+y)*n+col]:0.f;
        __syncthreads();
        for(int j=0;j<16;++j) acc+=sa[y][j]*sb[j][x];
        __syncthreads();
    }
    if(r<m && col<n) c[r*n+col]=acc;
}

extern "C" __global__ void filter1(const float* x,const float* w,float* y,int n){
    __shared__ float s[132];
    int t=threadIdx.x,base=blockIdx.x*128;
    for(int j=t;j<132;j+=128){
        int k=base+j-2;
        s[j]=(k>=0 && k<n)?x[k]:0.f;
    }
    __syncthreads();
    if(base+t<n){
        float acc=0;
        for(int j=0;j<5;j++) acc+=s[t+j]*w[j];
        y[base+t]=acc;
    }
}

extern "C" __global__ void blur(const float* a,float* b,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h) return;
    float total=0; int cnt=0;
    for(int r=y-1;r<=y+1;r++)
        for(int c=x-1;c<=x+1;c++)
            if(r>=0 && r<h && c>=0 && c<w){
                total+=a[r*w+c]; cnt++;
            }
    b[y*w+x]=total/cnt;
}

extern "C" __global__ void sumBlocks(const float* x,float* part,int n){
    __shared__ float s[256];
    int t=threadIdx.x,i=blockIdx.x*512+t;
    s[t]=(i<n?x[i]:0.f)+(i+256<n?x[i+256]:0.f);
    __syncthreads();
    for(int d=128;d>0;d>>=1){
        if(t<d) s[t]+=s[t+d];
        __syncthreads();
    }
    if(t==0) part[blockIdx.x]=s[0];
}

extern "C" __global__ void histogram(const unsigned* x,unsigned* hist,int n,int K){
    extern __shared__ unsigned bins[];
    int t=threadIdx.x,B=blockDim.x;
    for(int j=t;j<K;j+=B) bins[j]=0;
    __syncthreads();
    for(int i=blockIdx.x*B+t;i<n;i+=gridDim.x*B)
        atomicAdd(&bins[x[i]%K],1u);
    __syncthreads();
    for(int j=t;j<K;j+=B)
        if(bins[j]) atomicAdd(&hist[j],bins[j]);
}

extern "C" __global__ void scanOne(const int* x,int* y,int n){
    __shared__ int s[256];
    int t=threadIdx.x;
    s[t]=t<n?x[t]:0;
    __syncthreads();
    for(int d=1;d<256;d*=2){
        int a=t>=d?s[t-d]:0;
        __syncthreads();
        s[t]+=a;
        __syncthreads();
    }
    if(t<n) y[t]=s[t];
}

extern "C" __global__ void warpSum(const float* x,float* part,int n){
    __shared__ float sub[8];
    int t=threadIdx.x,i=blockIdx.x*256+t;
    float v=i<n?x[i]:0.f;
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
    if(t%32==0) sub[t/32]=v;
    __syncthreads();
    if(t<32){
        v=t<8?sub[t]:0.f;
        for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
        if(t==0) part[blockIdx.x]=v;
    }
}

extern "C" __global__ void star(const float* a,float* b,int w,int h,int d){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    int z=blockIdx.z*blockDim.z+threadIdx.z;
    if(x<=0 || x>=w-1 || y<=0 || y>=h-1 || z<=0 || z>=d-1) return;
    int i=(z*h+y)*w+x;
    b[i]=a[i]+a[i-1]+a[i+1]+a[i-w]+a[i+w]+a[i-w*h]+a[i+w*h];
}

extern "C" __global__ void positive(const float* x,float* y,int* count,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && x[i]>0.f){
        int j=atomicAdd(count,1);
        y[j]=x[i];
    }
}

extern "C" __global__ void dotBlocks(const float* a,const float* b,float* out,int n){
    __shared__ float s[128];
    int t=threadIdx.x;
    float v=0;
    for(int i=blockIdx.x*128+t;i<n;i+=128*gridDim.x) v+=a[i]*b[i];
    s[t]=v;
    __syncthreads();
    for(int d=64;d;d>>=1){
        if(t<d) s[t]+=s[t+d];
        __syncthreads();
    }
    if(t==0) atomicAdd(out,s[0]);
}

extern "C" __global__ void corr2(const float* x,const float* mask,float* y,
                                 int w,int h,int R){
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    int r=blockIdx.y*blockDim.y+threadIdx.y;
    if(c>=w || r>=h) return;
    float acc=0;
    for(int j=-R;j<=R;++j)
        for(int i=-R;i<=R;++i){
            int a=r+j,b=c+i;
            if(a>=0 && a<h && b>=0 && b<w)
                acc+=x[a*w+b]*mask[(j+R)*(2*R+1)+i+R];
        }
    y[r*w+c]=acc;
}

extern "C" __global__ void plain(const float* a,const float* b,float* c,
                                 int m,int n,int k){
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    int row=blockIdx.y*blockDim.y+threadIdx.y;
    if(row>=m || col>=n) return;
    float sum=0;
    for(int j=0;j<k;j++) sum+=a[row*k+j]*b[j*n+col];
    c[row*n+col]=sum;
}

extern "C" __global__ void blockMax(const float* x,float* partial,int n){
    __shared__ float buf[128];
    int t=threadIdx.x,i=blockIdx.x*128+t;
    buf[t]=i<n?x[i]:-__int_as_float(0x7f800000);
    __syncthreads();
    for(int d=64;d;d>>=1){
        if(t<d) buf[t]=fmaxf(buf[t],buf[t+d]);
        __syncthreads();
    }
    if(t==0) partial[blockIdx.x]=buf[0];
}

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
static void check(cudaError_t e){
    if(e!=cudaSuccess){
        std::fprintf(stderr,"%s\n",cudaGetErrorString(e));
        std::exit(1);
    }
}
extern "C" __global__ void vadd(const float*,const float*,float*,int);
int main(){
    const int n=1003;
    const size_t bytes=size_t(n)*sizeof(float);
    std::vector<float> x(n,1.f),y(n,2.f),z(n);
    float *a=nullptr,*b=nullptr,*c=nullptr;
    check(cudaMalloc((void**)&a,bytes));
    check(cudaMalloc((void**)&b,bytes));
    check(cudaMalloc((void**)&c,bytes));
    check(cudaMemcpy(a,x.data(),bytes,cudaMemcpyHostToDevice));
    check(cudaMemcpy(b,y.data(),bytes,cudaMemcpyHostToDevice));
    vadd<<<(n+255)/256,256>>>(a,b,c,n);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(z.data(),c,bytes,cudaMemcpyDeviceToHost));
    check(cudaFree(c)); check(cudaFree(b)); check(cudaFree(a));
    for(float v:z) if(v!=3.f) return 2;
    return 0;
}
