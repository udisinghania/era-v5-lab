import pathlib
p=pathlib.Path('outputs/team5-week1-audited-v2/teams/05-architecture/harness/input_utils.py');s=p.read_text(encoding='utf8').replace('def add_stream(self,ids,trim_padding=False):','def add_stream(self,ids,trim_padding=False,max_documents=0):')
s=s.replace("            start=int(end)+1\n        if start<len(a):self.add(a[start:])", "            start=int(end)+1\n            if max_documents and len(self.docs)>=max_documents:return\n        if start<len(a):self.add(a[start:])")
s=s.replace("self.add_stream(data)\n", "self.add_stream(data,max_documents=max_documents)\n").replace("self.add_stream(data.numpy())", "self.add_stream(data.numpy(),max_documents=max_documents)")
s=s.replace("for row in data:self.add_stream(row.numpy(),trim_padding=True)", "for row in data:\n                            self.add_stream(row.numpy(),trim_padding=True,max_documents=max_documents)\n                            if max_documents and len(self.docs)>=max_documents:break")
s=s.replace('# Binary ingestion currently scans a shard to recover structural boundaries; the slice selects documents afterwards.', '# Fingerprinting and delimiter scanning inspect the shard; byte reconstruction/cache writing stops at the document limit.')
p.write_text(s,encoding='utf8')
