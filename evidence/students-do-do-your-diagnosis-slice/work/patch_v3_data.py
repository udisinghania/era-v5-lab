import pathlib
p=pathlib.Path('outputs/team5-week1-audited-v3/teams/05-architecture/harness/input_utils.py');s=p.read_text(encoding='utf8');s=s.replace('self.docs=[];self.sources=[];self.offset=0','self.docs=[];self.sources=[];self.offset=0;self.slice_by_offset={};self.labels=["slice_0"];self.current_slice="slice_0"')
s=s.replace("arr=arr.astype('<u4',copy=False);arr.tofile(self.writer)", "self.slice_by_offset[self.offset]=self.current_slice\n        arr=arr.astype('<u4',copy=False);arr.tofile(self.writer)")
s=s.replace("elif line.strip():self.add_text(json.loads(line)['text'])", "elif line.strip():\n                            row=json.loads(line);self.current_slice=row.get('slice_id',row.get('domain',self.labels[0])) if len(self.labels)>1 else self.labels[0]\n                            if self.current_slice not in self.labels:raise ValueError('Unknown slice label: '+str(self.current_slice))\n                            self.add_text(row['text'])")
p.write_text(s,encoding='utf8')
