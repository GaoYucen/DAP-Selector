using Bits=array<unsigned long long,19>;
struct Mix{size_t operator()(const Bits&k)const{
 size_t h=0;for(auto i:k)h^=i+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2);return h;}};
unordered_map<Bits,int,Mix> dict;
Key head(n,-1),link(starts[W]),idx(n),lo(n),comp(n,-1),stack,seq;
vector<Bits> masks(n);
for(int w=0;w<W;w++){
 fill(head.begin(),head.end(),-1);
 for(int e=starts[w];e<starts[w+1];e++){int u=s[ids[e]];link[e]=head[u];head[u]=e;}
 int tick=0,num=0;
 auto dfs=[&](auto&&self,int u)->void{
  idx[u]=lo[u]=++tick;stack.push_back(u);
  for(int e=head[u];e>=0;e=link[e]){
   int v=d[ids[e]];visits++;
   if(!idx[v]){self(self,v);lo[u]=min(lo[u],lo[v]);}
   else if(comp[v]<0)lo[u]=min(lo[u],idx[v]);
  }
  if(lo[u]==idx[u]){
   int v;do{v=stack.back();stack.pop_back();comp[v]=num;seq.push_back(v);}while(v!=u);
   masks[num++]={};
  }
 };
 for(int a=0;a<m;a++)if(!idx[pool[a]])dfs(dfs,pool[a]);
 for(int a=0;a<m;a++)masks[comp[pool[a]]][a/64]|=1ULL<<(a%64);
 for(auto it=seq.rbegin();it!=seq.rend();it++){
  int u=*it;auto&b=masks[comp[u]];
  for(int e=head[u];e>=0;e=link[e]){
   auto&v=masks[comp[d[ids[e]]]];visits++;
   for(int i=0;i<19;i++)v[i]|=b[i];
  }
 }
 for(int u:seq){
  auto&b=masks[comp[u]];auto [it,added]=dict.try_emplace(b,terms.size());int j=it->second;
  if(added){
   terms.emplace_back();
   for(int l=0;l<19;l++)for(auto z=b[l];z;z&=z-1){int a=64*l+__builtin_ctzll(z);own[a].push_back(j);terms.back().push_back(a);}
   M.resize(M.size()+h);
  }
  for(int i=0;i<h;i++)M[j*h+i]+=X[u*h+i];
  idx[u]=0;comp[u]=-1;
 }
 seq.clear();
}
