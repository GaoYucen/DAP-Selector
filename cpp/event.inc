// No candidate-by-region singleton matrix is needed for this path.
extern "C" void events(Index*g,int k,int*o,int prune,double*log){
 int h=g->h,m=g->m,N=g->terms.size();
 Key owner(N,-1),inside(m);vector<double>r(h),ub(m);
 auto &Y=g->Y;auto&A=g->A;fill(Y.begin(),Y.end(),0.);fill(A.begin(),A.end(),0.);
 for(int l=k-1;l>=0;l--){
  inside[o[l]]=1;
  for(int t:g->own[o[l]])owner[t]=l;
 }
 // owner = earliest still present original, -1 available, -2 permanently covered.
 auto move=[&](int t,int sign){
  double*v=&g->M[t*h];double mass=0;
  for(int i=0;i<h;i++){Y[i]-=sign*v[i];mass+=v[i];}
  for(int j:g->terms[t]){
   ub[j]+=sign*mass;
   double*a=&A[j*h];for(int i=0;i<h;i++)a[i]+=sign*v[i];
  }
  log[3]++;
 };
 for(int t=0;t<N;t++){
  for(int i=0;i<h;i++)Y[i]+=g->M[t*h+i];
  if(owner[t]==-1)move(t,1);
 }
 for(int l=k-1;l>=0;l--){
  int old=o[l];for(int t:g->own[old])if(owner[t]==l){move(t,1);owner[t]=-1;}
  for(int i=0;i<h;i++)r[i]=max(0.,1-Y[i]);
  auto gain=[&](int j){double v=0;for(int i=0;i<h;i++)v+=min(r[i],A[j*h+i]);return v;};
  int win=old;double top=gain(old);
  for(int j=0;j<m;j++)if(!inside[j]){
   log[0]++;if(prune&&ub[j]<top-1e-9)continue;
   log[1]++;double v=gain(j);if(v>top+1e-10)top=v,win=j;
  }
  inside[old]=0;inside[win]=1;o[l]=win;log[2]+=win!=old;
  for(int t:g->own[win]){
   if(owner[t]==-1)move(t,-1);
   owner[t]=-2;
  }
 }
 assert(log[3]<=2*N);
}
