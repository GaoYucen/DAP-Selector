#include "scale.cpp"
#include <random>
#include <queue>
#include <chrono>
using namespace std;
using Clock=chrono::steady_clock;
double tmnow(){return chrono::duration<double>(Clock::now().time_since_epoch()).count();}
// Randomize each edge's live worlds independently, count rounded without bias.
extern "C" Index* build(int n,int m,int h,int*pool,int W,int E,int*s,int*d,double*p,double*X,int seed,double*log){
 bool light=seed< -1000000;if(light)seed+=1000000;bool joint=seed<0;mt19937_64 rnd(abs(seed));vector<Key> live(W);Key ids,starts(1,0);
 for(int j=0;j<E;j++){
  double z=W*p[j];int q=int(z)+(generate_canonical<double,53>(rnd)<z-int(z));
  unsigned __int128 mask=0;int r=min(q,W-q);
  while(r){
   int b=uniform_int_distribution<int>(0,W-1)(rnd);auto bit=((unsigned __int128)1)<<b;
   if(!(mask&bit)){mask|=bit;r--;if(q<=W/2)live[b].push_back(j);}
  }
  if(q>W/2)for(int i=0;i<W;i++)if(!(mask>>i&1))live[i].push_back(j);
 }
 for(auto &a:live){ids.insert(ids.end(),a.begin(),a.end());starts.push_back(ids.size());}
 log[0]=ids.size();
 return new Index(n,m,h,pool,W,s,d,starts.data(),ids.data(),X,joint,light);
}
double addg(double*a,double*y,int h){
 double g=0;for(int i=0;i<h;i++)g+=min(a[i],max(0.,1-y[i]));return g;
}
void forwardpick(int m,int h,int k,double*V,int*o,Index*g){
 vector<double>zero(h);if(g)g->reset();auto y=g?g->Y.data():zero.data();
 using T=tuple<double,int,int>;priority_queue<T>q;
 for(int j=0;j<m;j++)q.emplace(addg(V+j*h,y,h),-j,0);
 for(int t=0;t<k;){
  auto [v,b,z]=q.top();q.pop();int a=-b;
  if(z<t){q.emplace(addg(V+a*h,y,h),b,t);continue;}
  o[t++]=a;
  if(g)g->update(a,1);else for(int i=0;i<h;i++)y[i]+=V[a*h+i];
 }
}
extern "C" void greedy(Index*g,int k,int*o){forwardpick(g->m,g->h,k,g->A.data(),o,g);}
extern "C" void piic(int n,int m,int h,int k,int*pool,int E,int*s,int*d,double*p,double*X,int*o,int depth){
 Key index(n,-1);vector<double>V(m*h);
 for(int j=0;j<m;j++){index[pool[j]]=j;copy_n(X+pool[j]*h,h,V.data()+j*h);}
 vector<double>H;
 if(depth==2){
  H.assign(X,X+n*h);for(int a=0;a<E;a++)for(int i=0;i<h;i++)H[s[a]*h+i]+=p[a]*X[d[a]*h+i];
 }
 double*U=depth==2?H.data():X;
 if(depth)for(int a=0;a<E;a++){int j=index[s[a]];if(j>=0)for(int i=0;i<h;i++)V[j*h+i]+=p[a]*U[d[a]*h+i];}
 forwardpick(m,h,k,V.data(),o,nullptr);
}
extern "C" void sweep(Index*g,int k,int*o,int blocked,double*log){
 const int B=4;
 int m=g->m,h=g->h,N=g->terms.size();g->reset();Key inside(m);
 for(int l=0;l<k;l++){inside[o[l]]=1;g->update(o[l],1);}
 Key block(h),ord(h);iota(ord.begin(),ord.end(),0);
 vector<double>mass,avail;
 if(blocked){
  sort(ord.begin(),ord.end(),[&](int i,int j){return g->Y[i]<g->Y[j];});
  int num=0;for(int i:ord)num+=g->Y[i]<1;
  for(int i=0;i<h;i++)block[ord[i]]=i<num?i*3/num:3;
  mass.resize(N*B);avail.resize(m*B);
  for(int t=0;t<N;t++)for(int i=0;i<h;i++)mass[t*B+block[i]]+=g->M[t*h+i];
  for(int j=0;j<m;j++)for(int i=0;i<h;i++)avail[j*B+block[i]]+=g->A[j*h+i];
 }
 auto update=[&](int a,int e){
  g->update(a,e);if(blocked)for(int t:g->own[a])if(g->cnt[t]==(e==1))
   for(int j:g->terms[t])for(int b=0;b<B;b++)avail[j*B+b]-=e*mass[t*B+b];
 };
 vector<double>r(h);
 for(int l=k-1;l>=0;l--){
  int old=o[l];update(old,-1);
  double cap[B]={};
  for(int i=0;i<h;i++){r[i]=max(0.,1-g->Y[i]);cap[block[i]]+=r[i];}
  auto gain=[&](int j){double v=0;for(int i=0;i<h;i++)v+=min(r[i],g->A[j*h+i]);return v;};
  double top=gain(old);int win=old;
  for(int j=0;j<m;j++)if(!inside[j]){
   log[0]++;
   if(blocked){double v=0;for(int b=0;b<B;b++)v+=min(cap[b],avail[j*B+b]);if(v<top-1e-9)continue;}
   log[1]++;double v=gain(j);if(v>top+1e-10)top=v,win=j;
  }
  log[2]+=win!=old;inside[old]=0;inside[win]=1;o[l]=win;update(win,1);
 }
}
extern "C" long long visits(Index*g){return g->visits;}
extern "C" void value(Index*g,int k,int*o,double*y){
 g->reset();for(int j=0;j<k;j++)lazyadd(g,o[j]);copy_n(g->Y.data(),g->h,y);
}

#include "event.inc"
extern "C" void onDemand(Index*g,int k,int*o){
 g->reset();using T=tuple<double,int,int>;priority_queue<T>q;
 vector<double>f(g->h,1.);
 for(int j=0;j<g->m;j++)q.emplace(addg(g->V.data()+j*g->h,g->Y.data(),g->h),-j,0);
 for(int t=0;t<k;){
  auto [v,b,z]=q.top();q.pop();int a=-b;
  if(z<t){q.emplace(lazygain(g,a,f.data()),b,t);continue;}
  o[t++]=a;lazyadd(g,a);
 }
}
extern "C" void onDemandPP(Index*g,int k,int*o){
 g->reset();
 int m=g->m,h=g->h;
 vector<double> mg1(m), mg2(m), f(h,1.), y_tmp(h), acc(h);
 vector<int> prev_best(m,-1), flag(m,0), cur_stamp(g->terms.size(),0);
 int stamp=0, cur_best=-1; double cur_best_g=-1.;
 using T=pair<double,int>;
 priority_queue<T> q;
 for(int j=0;j<m;j++){
  double g1=addg(g->V.data()+j*h,g->Y.data(),h);
  mg1[j]=g1; flag[j]=0;
  if(cur_best>=0){
   prev_best[j]=cur_best;
   fill(acc.begin(),acc.end(),0.);
   for(int tid:g->own[j])if(cur_stamp[tid]!=stamp)for(int i=0;i<h;i++)acc[i]+=g->M[tid*h+i];
   double g2=0; for(int i=0;i<h;i++)g2+=min(acc[i],max(0.,1.-y_tmp[i]));
   mg2[j]=g2;
  }
  if(g1>cur_best_g){
   cur_best_g=g1; cur_best=j; stamp++;
   copy_n(g->V.data()+cur_best*h,h,y_tmp.data());
   for(int tid:g->own[cur_best])cur_stamp[tid]=stamp;
  }
  q.emplace(g1,-j);
 }
 int last_seed=-1; cur_best=-1; cur_best_g=-1.;
 for(int t=0;t<k;){
  auto [val,neg_u]=q.top(); q.pop(); int u=-neg_u;
  if(flag[u]==t){
   o[t++]=u; lazyadd(g,u);
   last_seed=u; cur_best=-1; cur_best_g=-1.;
   continue;
  }
  if(prev_best[u]==last_seed && flag[u]==t-1){
   mg1[u]=mg2[u]; prev_best[u]=-1;
  }else{
   mg1[u]=lazygain(g,u,f.data());
   if(cur_best>=0){
    prev_best[u]=cur_best;
    fill(acc.begin(),acc.end(),0.);
    for(int tid:g->own[u])if(!g->cnt[tid] && cur_stamp[tid]!=stamp)
     for(int i=0;i<h;i++)acc[i]+=g->M[tid*h+i];
    double g2=0; for(int i=0;i<h;i++)g2+=min(acc[i],max(0.,1.-y_tmp[i]));
    mg2[u]=g2;
   }else{
    prev_best[u]=-1;
   }
  }
  flag[u]=t;
  if(mg1[u]>cur_best_g){
   cur_best_g=mg1[u]; cur_best=u; stamp++;
   copy_n(g->Y.data(),h,y_tmp.data());
   for(int tid:g->own[cur_best])if(!g->cnt[tid]){
    cur_stamp[tid]=stamp;
    for(int i=0;i<h;i++)y_tmp[i]+=g->M[tid*h+i];
   }
  }
  q.emplace(mg1[u],-u);
 }
}
#include "safe.inc"
extern "C" void prior(int m,int h,int k,double*P,int*o){forwardpick(m,h,k,P,o,nullptr);}
extern "C" void prepare_pool(int n,int m,int h,int*pool,int E,int*s,int*d,double*p,double*X,double*P){
 Key index(n,-1);
 for(int j=0;j<m;j++){index[pool[j]]=j;copy_n(X+pool[j]*h,h,P+j*h);}
 for(int a=0;a<E;a++){int j=index[s[a]];if(j>=0){double pa=p[a];double*dst=P+j*h;const double*src=X+d[a]*h;for(int i=0;i<h;i++)dst[i]+=pa*src[i];}}
}
// Candidate-constrained RR-set influence maximization (IMM / OPIM-C style reverse BFS + max-cover).
extern "C" void rr_select(int n,int m,int k,int*pool,int E,int*s,int*d,double*p,int theta,int seed,int*o){
 Key pmap(n,-1);
 for(int j=0;j<m;j++)pmap[pool[j]]=j;
 vector<int> rhead(n,-1), rnext(E), rsrc(E);
 vector<double> rp(E);
 for(int e=0;e<E;e++){rsrc[e]=s[e];rp[e]=p[e];rnext[e]=rhead[d[e]];rhead[d[e]]=e;}
 mt19937_64 rnd(seed);
 uniform_int_distribution<int> uni(0,n-1);
 vector<int> seen(n,0), q;
 vector<vector<int>> rr_sets(theta), cov(m);
 vector<int> deg(m,0);
 for(int r=0;r<theta;r++){
  int root=uni(rnd); int tick=r+1; q.clear();
  seen[root]=tick; q.push_back(root);
  for(int qi=0;qi<(int)q.size();qi++){
   int v=q[qi];
   if(pmap[v]>=0){int pj=pmap[v]; rr_sets[r].push_back(pj); cov[pj].push_back(r); deg[pj]++;}
   for(int e=rhead[v];e>=0;e=rnext[e]){
    int u=rsrc[e];
    if(seen[u]!=tick && generate_canonical<double,53>(rnd)<rp[e]){seen[u]=tick;q.push_back(u);}
   }
  }
 }
 vector<char> dead(theta,0), used(m,0);
 priority_queue<pair<int,int>> pq;
 for(int j=0;j<m;j++)pq.emplace(deg[j],-j);
 int picked=0;
 while(picked<k && !pq.empty()){
  auto [cnt,nj]=pq.top(); pq.pop(); int j=-nj;
  if(used[j])continue;
  if(cnt!=deg[j]){pq.emplace(deg[j],-j);continue;}
  used[j]=1; o[picked++]=j;
  for(int r:cov[j])if(!dead[r]){
   dead[r]=1;
   for(int pj:rr_sets[r])if(!used[pj])deg[pj]--;
  }
 }
 for(int j=0;picked<k&&j<m;j++)if(!used[j])o[picked++]=j;
}
// Faithful OneRound-BwA (Zhang et al., KDD 2026): RR-set multilinear Frank-Wolfe + one-shot rounding.
extern "C" void oneround_bwa(int n,int m,int k,int*pool,int E,int*s,int*d,double*p,int theta,int steps,int seed,int*o){
 Key pmap(n,-1);
 for(int j=0;j<m;j++)pmap[pool[j]]=j;
 vector<int> rhead(n,-1), rnext(E), rsrc(E);
 vector<double> rp(E);
 for(int e=0;e<E;e++){rsrc[e]=s[e];rp[e]=p[e];rnext[e]=rhead[d[e]];rhead[d[e]]=e;}
 mt19937_64 rnd(seed);
 uniform_int_distribution<int> uni(0,n-1);
 vector<int> seen(n,0), q;
 vector<vector<int>> rr_sets(theta);
 for(int r=0;r<theta;r++){
  int root=uni(rnd); int tick=r+1; q.clear();
  seen[root]=tick; q.push_back(root);
  for(int qi=0;qi<(int)q.size();qi++){
   int v=q[qi];
   if(pmap[v]>=0)rr_sets[r].push_back(pmap[v]);
   for(int e=rhead[v];e>=0;e=rnext[e]){
    int u=rsrc[e];
    if(seen[u]!=tick && generate_canonical<double,53>(rnd)<rp[e]){seen[u]=tick;q.push_back(u);}
   }
  }
 }
 vector<double> x(m,0.0), grad(m,0.0);
 vector<int> ord(m); iota(ord.begin(),ord.end(),0);
 double eta=1.0/steps;
 for(int t=0;t<steps;t++){
  fill(grad.begin(),grad.end(),0.0);
  for(int r=0;r<theta;r++){
   auto &R=rr_sets[r];
   if(R.empty())continue;
   // Exact product excluding each element without division by zero
   int sz=(int)R.size();
   if(sz==1){grad[R[0]]+=1.0; continue;}
   double prod=1.0; int zcnt=0;
   for(int j:R){double v=1.0-x[j]; if(v<=1e-12)zcnt++; else prod*=v;}
   if(zcnt==0){for(int j:R)grad[j]+=prod/(1.0-x[j]);}
   else if(zcnt==1){for(int j:R)if(1.0-x[j]<=1e-12)grad[j]+=prod;}
  }
  nth_element(ord.begin(),ord.begin()+k,ord.end(),[&](int a,int b){return grad[a]>grad[b]||(grad[a]==grad[b]&&a<b);});
  for(int i=0;i<k;i++)x[ord[i]]=min(1.0,x[ord[i]]+eta);
 }
 // One-shot rounding via fractional value (tie-broken by final multilinear gradient)
 iota(ord.begin(),ord.end(),0);
 partial_sort(ord.begin(),ord.begin()+k,ord.end(),[&](int a,int b){
  if(fabs(x[a]-x[b])>1e-9)return x[a]>x[b];
  return grad[a]>grad[b]||(grad[a]==grad[b]&&a<b);
 });
 for(int i=0;i<k;i++)o[i]=ord[i];
}
#include "batch.inc"
