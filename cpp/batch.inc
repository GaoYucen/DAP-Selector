extern "C" void appendbatch(Index*g,Index*b,int old,int more){
 int h=g->h,n=g->terms.size();double f=double(old)/(old+more);
 for(double&v:g->M)v*=f;
 for(double&v:b->M)v*=1-f;
 g->M.insert(g->M.end(),b->M.begin(),b->M.end());
 for(int j=0;j<g->m;j++)for(int i:b->own[j])g->own[j].push_back(i+n);
 for(auto&t:b->terms)g->terms.push_back(std::move(t));
}
