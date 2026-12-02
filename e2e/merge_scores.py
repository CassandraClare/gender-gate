import json,sys
a=json.load(open(sys.argv[1]))
for f in sys.argv[3:]:
    b=json.load(open(f)); assert b['ids']==a['ids']; a['lm'].update(b['lm'])
json.dump(a,open(sys.argv[2],'w')); print('merged LMs:',list(a['lm']))
