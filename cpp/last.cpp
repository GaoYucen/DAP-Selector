#include <vector>
#include <algorithm>
#include <random>
using namespace std;
extern "C" void audit(int n,int e,int*s,int*d,double*p,int k,int*S,int*T,double*x,int N,double*out){
 vector<int>head(n),link(e),q,seen(n);vector<vector<int>>edges(3);
 for(int i=0;i<e;i++)edges[p[i]==.01?0:p[i]==.05?1:2].push_back(i);
 mt19937_64 gen(197401);double pr[3]={.01,.05,.1};
 for(int w=0;w<N;w++){
  fill(head.begin(),head.end(),-1);
  for(int j=0;j<3;j++){
   geometric_distribution<int> skip(pr[j]);auto &v=edges[j];
   for(int t=skip(gen);t<(int)v.size();t+=1+skip(gen)){int b=v[t];link[b]=head[s[b]];head[s[b]]=b;}
  }
  for(int j=0;j<2;j++){
   int tick=2*w+j+1;q.clear();auto add=[&](int u){if(seen[u]!=tick){seen[u]=tick;q.push_back(u);}};
   for(int i=0;i<k;i++)add(j?T[i]:S[i]);
   auto y=&out[(w*2+j)*100];
   for(int i=0;i<(int)q.size();i++){
    int u=q[i];for(int a=0;a<100;a++)y[a]+=x[u*100+a];
    for(int b=head[u];b>=0;b=link[b])add(d[b]);
   }
  }
 }
}
