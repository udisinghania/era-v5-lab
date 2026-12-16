import pathlib
p=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture/harness/input_utils.py');s=p.read_text(encoding='utf8').replace("return dict(generator=self.generator.get_state(),orders=self.orders,positions=self.positions)","return dict(generator=self.generator.get_state().clone(),orders=[order[:] for order in self.orders],positions=self.positions[:])").replace("self.orders=state['orders'];self.positions=state['positions']","self.orders=[order[:] for order in state['orders']];self.positions=state['positions'][:]");p.write_text(s,encoding='utf8')
p=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture/harness/train.py');s=p.read_text(encoding='utf8');insert='''
def aggregate_layer_metrics(batches,k):
 total=sum(count for count,_ in batches);result=[]
 for layer in range(len(batches[0][1])):
  row={};keys=set().union(*(stats[layer] for _,stats in batches))
  for key in keys:
   values=[(count,stats[layer][key]) for count,stats in batches if key in stats[layer]];denom=sum(n for n,_ in values);sample=values[0][1]
   if key=='moe/expert_counts':row[key]=[sum(value[i] for _,value in values) for i in range(len(sample))]
   elif type(sample) in (int,float):row[key]=sum(n*value for n,value in values)/denom
   elif isinstance(sample,list) and sample and all(type(x) in (int,float) for x in sample):row[key]=[sum(n*value[i] for n,value in values)/denom for i in range(len(sample))]
   else:row[key]=values[-1][1]
  if 'moe/expert_counts' in row:
   counts=row['moe/expert_counts'];assigned=sum(counts);e=len(counts);fraction=[v/assigned if assigned else 0 for v in counts];entropy=-sum(p*math.log(p) for p in fraction if p>0)/math.log(e) if e>1 else 0.
   row['moe/utilization_entropy']=entropy;row['moe/max_load_violation']=max(counts)/(k*total/e)-1;row['moe/dead_expert_count']=sum(v==0 for v in counts)
   for a,b in [('moe/utilization_entropy','explain/expert_utilization_entropy'),('moe/max_load_violation','explain/max_load_violation'),('moe/dead_expert_count','explain/dead_expert_count')]:
    if b in row:row[b]=row[a]
  result.append(row)
 return result

'''
s=s.replace('def main():',insert+'def main():');s=s.replace("observed={label:0 for label in corpus.labels}","observed={label:0 for label in corpus.labels};layer_batches=[]").replace('layers=current_layers\n', 'layers=current_layers;layer_batches.append((count,current_layers))\n');s=s.replace('   for name,param in model.named_parameters():','   layers=aggregate_layer_metrics(layer_batches,c[\'moe\'][\'num_experts_per_tok\'])\n   for name,param in model.named_parameters():')
p.write_text(s,encoding='utf8')
