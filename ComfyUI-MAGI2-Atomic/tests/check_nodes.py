"""Offline schema, batch, event delivery and cancellation checks. No GPU required."""
import importlib.util
import os
from pathlib import Path
import tempfile
import json
import sys
import time

root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('atomic',root/'__init__.py',submodule_search_locations=[str(root)])
atomic=importlib.util.module_from_spec(spec)
sys.modules['atomic']=atomic
spec.loader.exec_module(atomic)
from atomic import runner
registry=atomic.NODE_CLASS_MAPPINGS
assert set(registry)==set(atomic.NODE_DISPLAY_NAME_MAPPINGS)
seen=set()
for file in sorted((root/'examples').glob('*.json')):
    graph=json.loads(file.read_text())
    for i,node in graph.items():
        name=node['class_type']
        if name in ('CreateVideo','SaveVideo'):continue
        cls=registry[name]
        schema=cls.INPUT_TYPES()
        inputs={**schema['required'],**schema.get('optional',{})}
        assert set(schema['required'])<=set(node['inputs'])<=set(inputs)
        for key,value in node['inputs'].items():
            kind=inputs[key][0]
            if isinstance(value,list):
                source=registry[graph[value[0]]['class_type']]
                assert source.RETURN_TYPES[value[1]]==kind
            elif isinstance(kind,list):
                assert value in kind,(key,value)
    if graph['2']['class_type']=='AtomicMagi2Probe':
        assert len(graph)==2 and graph['2']['inputs']['probe_steps']==2
        assert graph['2']['inputs']['steps']==16
        seen.add(file.name)
        continue
    assert graph['4']['inputs']==dict(images=['3',0],audio=['3',1],fps=['3',2])
    assert len(graph['1']['inputs']['prompts'].split('---'))==4
    seen.add(file.name)
assert len(seen)==15
os.environ['ATOMIC_INT8_EXPERTS']='1'
env=runner.native_env(0,root,'mma_fast')
assert 'ATOMIC_INT8_EXPERTS' not in env and env['ATOMIC_RMS']=='1'
env=runner.native_env(0,root,'mma_i8',24)
assert env['ATOMIC_GEMM']=='mma' and env['ATOMIC_INT8_EXPERTS']=='1' and env['ATOMIC_PIN_GIB']=='24'
for key in ('ATOMIC_STRIPE','ATOMIC_ROPE','ATOMIC_NORM','ATOMIC_H256','ATOMIC_RMS','ATOMIC_PROJ'):
    assert env[key]=='1'
env=runner.native_env(0,root,'mma_fused')
assert env['ATOMIC_GEMM']=='mma' and env['ATOMIC_STRIPE']=='1' and 'ATOMIC_INT8_EXPERTS' not in env
del os.environ['ATOMIC_INT8_EXPERTS']
assert runner.cache_plan(144,12,175*runner.GIB,31*runner.GIB,60980)==(144,12)
assert runner.cache_plan(144,12,28*runner.GIB,21*runner.GIB,60980)==(0,2)
assert runner.cache_plan(0,0,100*runner.GIB,31*runner.GIB,60980)==(0,0)
progress=[]
events = json.dumps(dict(event="step", step=1)) + chr(10) + json.dumps(dict(event="done"))
runner.run_events([sys.executable,'-c','print('+repr(events)+')'],
                  os.environ.copy(),progress.append,lambda:None)
assert progress==[1]
def stop():raise InterruptedError
start=time.monotonic()
try:
    runner.run_events([sys.executable,'-c','import time;time.sleep(12)'],os.environ.copy(),progress.append,stop)
except InterruptedError:pass
else:raise AssertionError
assert time.monotonic()-start < 5
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    print("checkpoint",runner.checkpoint_bits(path))
    assert runner.checkpoint_bits(path)==3
print(len(seen),'workflows, 4 nodes, cache planning, progress delivery, cancellation OK')
