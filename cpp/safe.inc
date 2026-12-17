extern "C" void safe(Index*g,int k,int*o,int*order,int*mask,int mode,double*log){
 int h=g->h,m=g->m,N=g->terms.size();
 Key owner(N,-1),inside(m);vector<double>r(h),low(m),high(m),mid(m);
 auto &Y=g->Y;auto&A=g->A;fill(Y.begin(),Y.end(),0.);fill(A.begin(),A.end(),0.);
 for(int l=k-1;l>=0;l--){
  inside[o[l]]=1;
  for(int t:g->own[o[l]])owner[t]=l;
 }
 for(int t=0;t<N;t++)if(owner[t]>=0)for(int i=0;i<h;i++)Y[i]+=g->M[t*h+i];
 if(mode==3)for(int i=0;i<h;i++)mask[i]=Y[i]>=1;
 if(mode==4)for(int i=0;i<h;i++)mask[i]=Y[i]>=1?1:(mask[i]?2:0);
 auto move=[&](int t,int sign,bool init){
  double*v=&g->M[t*h];double b=0,a=0,c=0;
  for(int i=0;i<h;i++){
   if(!init)Y[i]-=sign*v[i];
   if(mask[i]==2)c+=v[i];else if(mode>=2&&mask[i])b+=v[i];else a+=v[i];
  }
  for(int j:g->terms[t]){
   if(mode==4)mid[j]+=sign*c;low[j]+=sign*a;high[j]+=sign*b;
   double*w=&A[j*h];for(int i=0;i<h;i++)w[i]+=sign*v[i];
  }
 };
 for(int t=0;t<N;t++)if(owner[t]==-1)move(t,1,true);
 for(int l=k-1;l>=0;l--){
  int old=o[l];for(int t:g->own[old])if(owner[t]==l){move(t,1,false);owner[t]=-1;}
  double b=0,a=0,c=0;
  for(int i=0;i<h;i++){r[i]=max(0.,1-Y[i]);if(mask[i]==2)c+=r[i];else if(mask[i])b+=r[i];else a+=r[i];}
  auto gain=[&](int j){double v=0;for(int i=0;i<h;i++)v+=min(r[i],A[j*h+i]);return v;};
  int win=old;double orig=gain(old),top=orig;
  for(int u=0;u<m;u++){
   int j=order[u];if(inside[j])continue;
   log[0]++;
   double bound=mode>=2?min(low[j],a)+min(high[j],b):low[j];
   if(mode==4)bound+=min(mid[j],c);
   if(mode&&bound<top-1e-9)continue;
   log[1]++;double v=gain(j);
   if(v>orig+1e-10 && (v>top || (v==top&&j<win)))top=v,win=j;
  }
  inside[old]=0;inside[win]=1;o[l]=win;log[2]+=win!=old;
  for(int t:g->own[win]){if(owner[t]==-1)move(t,-1,false);owner[t]=-2;}
 }
}
