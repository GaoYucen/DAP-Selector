#include <array>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include <numeric>
#include <cassert>
#include <cmath>
using namespace std;
using Key=vector<int>;
struct Hash{size_t operator()(Key const&k)const{size_t h=0;for(int i:k)h^=i+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2);return h;}};
struct Index{
 long long visits=0;int m,h;vector<Key> own,terms;vector<int>cnt;vector<double>M,V,A,Y;
 Index(int n,int m,int h,int*pool,int W,int*s,int*d,int*starts,int*ids,double*X,bool joint=false,bool light=false):m(m),h(h),own(m),V(m*h),Y(h){
  if(joint){
#include "joint.inc"
  }else{
  unordered_map<Key,int,Hash> dict;
  vector<Key>sig(n);Key head(n),link(starts[W]),q,touched;
  for(int w=0;w<W;w++){
   fill(head.begin(),head.end(),-1);
   for(int e=starts[w];e<starts[w+1];e++){int u=s[ids[e]];link[e]=head[u];head[u]=e;}
   for(int a=0;a<m;a++){
    q.clear();
    auto visit=[&](int u){auto&v=sig[u];if(v.empty())touched.push_back(u);else if(v.back()==a)return;v.push_back(a);q.push_back(u);};
    visit(pool[a]);
    for(int j=0;j<(int)q.size();j++)for(int e=head[q[j]];e>=0;e=link[e]){visits++;visit(d[ids[e]]);}
   }
   for(int u:touched){
    auto [it,added]=dict.emplace(sig[u],terms.size());int j=it->second;
    if(added){terms.push_back(sig[u]);for(int a:sig[u])own[a].push_back(j);M.resize(M.size()+h);}
    for(int i=0;i<h;i++)M[j*h+i]+=X[u*h+i];
    sig[u].clear();
   }
   touched.clear();
  }
  }
  for(double&v:M)v/=W;
  if(!light)for(int a=0;a<m;a++)for(int j:own[a])for(int i=0;i<h;i++)V[a*h+i]+=M[j*h+i];
  reset();
 }
 void reset(){cnt.assign(terms.size(),0);fill(Y.begin(),Y.end(),0);A=V;}
 void update(int a,int e){
  for(int j:own[a]){
   cnt[j]+=e;if(cnt[j]!=(e==1))continue;
   for(int i=0;i<h;i++)Y[i]+=e*M[j*h+i];
   for(int x:terms[j])for(int i=0;i<h;i++)A[x*h+i]-=e*M[j*h+i];
  }
 }
 double gain(int a,double*f){double sum=0;for(int i=0;i<h;i++)sum+=min(max(f[i]-Y[i],0.),A[a*h+i])/f[i];return sum;}
 double scan(int k,int*o,double*f,int rounds,int*logs){
  vector<char>used(m);
  if(rounds<0){
   rounds=-rounds;
   fill(cnt.begin(),cnt.end(),0);fill(Y.begin(),Y.end(),0);fill(A.begin(),A.end(),0);
   for(int j=0;j<k;j++){used[o[j]]=1;for(int t:own[o[j]])cnt[t]++;}
   for(int t=0;t<(int)terms.size();t++){
    if(cnt[t]){for(int i=0;i<h;i++)Y[i]+=M[t*h+i];}
    else for(int x:terms[t])for(int i=0;i<h;i++)A[x*h+i]+=M[t*h+i];
   }
  }else{
  reset();
  for(int j=0;j<k;j++){used[o[j]]=1;update(o[j],1);}}
  vector<double>r(h),inv(h);
  for(int i=0;i<h;i++)inv[i]=1./f[i];
  for(int p=0;p<rounds;p++){
   int n=0;
   for(int j=k-1;j>=0;j--){
    int old=o[j];update(old,-1);used[old]=0;
    for(int i=0;i<h;i++)r[i]=max(f[i]-Y[i],0.);
    auto val=[&](int a){double s=0;for(int i=0;i<h;i++)s+=min(A[a*h+i],r[i])*inv[i];return s;};
    double mx=val(old);
    for(int a=0;a<m;a++)if(!used[a]){double x=val(a);if(x>mx+1e-10)o[j]=a,mx=x;}
    update(o[j],1);used[o[j]]=1;n+=o[j]!=old;
   }
   logs[p]=n;if(!n)break;
  }
  double z=0;for(int i=0;i<h;i++)z+=min(1.,Y[i]/f[i]);return z/h;
 }
};
extern "C"{
Index* makeidx(int n,int m,int h,int*pool,int W,int*s,int*d,int*starts,int*ids,double*X){return new Index(n,m,h,pool,W,s,d,starts,ids,X);}
void drop(Index*x){delete x;}
int nrows(Index*x){return x->terms.size();}
int entries(Index*x){int n=0;for(auto&v:x->terms)n+=v.size();return n;}
void emit(Index*x,int*id,int*off,double**M,double**V){
 *M=x->M.data();*V=x->V.data();int i=0;*off++=0;
 for(auto&v:x->terms){for(int a:v){*id++=a;i++;}*off++=i;}
}
void lazyadd(Index*x,int a){
 for(int t:x->own[a])if(!x->cnt[t]++)
  for(int i=0;i<x->h;i++)x->Y[i]+=x->M[t*x->h+i];
}
double lazygain(Index*x,int a,double*f){
 int h=x->h;double*ptr=x->A.data()+a*h;
 fill(ptr,ptr+h,0.);
 for(int t:x->own[a])if(!x->cnt[t])
  for(int i=0;i<h;i++)ptr[i]+=x->M[t*h+i];
 return x->gain(a,f);
}
void clearidx(Index*x){x->reset();}
void addidx(Index*x,int a){x->update(a,1);}
double gain(Index*x,int a,double*f){return x->gain(a,f);}
double scan(Index*x,int k,int*o,double*f,int r,int*logs){return x->scan(k,o,f,r,logs);}
void evaluate(int n,int W,int*src,int*dst,int*start,int*ids,int L,int*O,int*beg,int*out){
 vector<int>head(n),link(start[W]),q,seen(n);
 for(int w=0;w<W;w++){
  fill(head.begin(),head.end(),-1);
  for(int j=start[w];j<start[w+1];j++){int u=src[ids[j]];link[j]=head[u];head[u]=j;}
  for(int b=0;b<L;b++){
   int tick=w*L+b+1;q.clear();
   auto push=[&](int u){if(seen[u]!=tick){q.push_back(u);seen[u]=tick;out[b*n+u]++;}};
   for(int j=beg[b];j<beg[b+1];j++)push(O[j]);
   for(int j=0;j<(int)q.size();j++)for(int e=head[q[j]];e>=0;e=link[e])push(dst[ids[e]]);
  }
 }
}
}
extern "C" void readstate(Index*x,double**A,double**Y){*A=x->A.data();*Y=x->Y.data();}
extern "C" void initset(Index*g,int*o,int k){
 g->reset();for(int i=0;i<k;i++)g->update(o[i],1);
}
extern "C" void info(Index*g,int*o,int k,double*U,double*Y,double*best){
 int h=g->h;vector<char>in(g->m);
 copy(g->Y.begin(),g->Y.end(),Y);fill(U,U+k*h,0.);
 for(int i=0;i<k;i++){
  in[o[i]]=1;
  for(int t:g->own[o[i]])if(g->cnt[t]==1)
    for(int j=0;j<h;j++)U[i*h+j]+=g->M[t*h+j];
 }
 fill(best,best+h,0.);double mx=-1;
 for(int a=0;a<g->m;a++)if(!in[a]){
  double v=0;for(int j=0;j<h;j++)v+=min(max(0.,1-Y[j]),g->A[a*h+j]);
  if(v>mx){mx=v;copy_n(&g->A[a*h],h,best);}
 }
}
extern "C" double probe(Index*g,int*o,int k,int i,int commit){
 int old=o[i],h=g->h;vector<char>in(g->m);for(int j=0;j<k;j++)in[o[j]]=1;
 g->update(old,-1);vector<double>r(h);
 for(int j=0;j<h;j++)r[j]=max(0.,1-g->Y[j]);
 auto val=[&](int a){double z=0;for(int j=0;j<h;j++)z+=min(r[j],g->A[a*h+j]);return z;};
 double init=val(old),best=init;int who=old;
 for(int a=0;a<g->m;a++)if(!in[a]){double z=val(a);if(z>best+1e-10)best=z,who=a;}
 if(commit)o[i]=who;g->update(o[i],1);return (best-init)/h;
}
extern "C" void undo(Index*g,int*o,int i,int old){
 if(o[i]!=old){g->update(o[i],-1);o[i]=old;g->update(old,1);}
}
extern "C" void pairs(Index*g,int*o,int k,int*log,double*delta){
 int h=g->h,m=g->m;
 auto value=[&](){double z=0;for(double v:g->Y)z+=min(1.,v);return z;};
 vector<double> f(h,1);
 vector<char> in(m);
 for(int i=0;i<k;i++)in[o[i]]=1;
 double base=value(),best=base;
 int bi=-1,bj=-1,bx=-1,by=-1;
 vector<pair<double,int>>w;
 for(int i=0;i<k;i++){
  g->update(o[i],-1);
  for(int j=0;j<i;j++){
   g->update(o[j],-1);double z=value();w.clear();
   for(int a=0;a<m;a++)if(!in[a])w.push_back({g->gain(a,f.data()),a});
   sort(w.rbegin(),w.rend());log[0]++;
   if(z+w[0].first+w[1].first>best+1e-10)log[1]++;
   for(int l=0;l+1<(int)w.size();l++){
    double v=z+w[l].first;
    if(v+w[l+1].first<=best+1e-10)break;
    int x=w[l].second;g->update(x,1);log[2]++;
    for(int t=l+1;t<(int)w.size()&&v+w[t].first>best+1e-10;t++){
     log[3]++;int y=w[t].second;double q=v+g->gain(y,f.data());
     if(q>best+1e-10){best=q;bi=i;bj=j;bx=x;by=y;}
    }
    g->update(x,-1);
   }
   g->update(o[j],1);
  }
  g->update(o[i],1);
 }
 if(bi>=0){o[bi]=bx;o[bj]=by;}
 *delta=(best-base)/h;
}
