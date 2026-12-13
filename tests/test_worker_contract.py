"""CPU-only contract tests: no torch import, model load, or inference."""
import ast
import base64
import importlib.util
import io
import pathlib
import time
import unittest
from PIL import Image
from fastapi import HTTPException
from pydantic import BaseModel, Field
ROOT = pathlib.Path(__file__).resolve().parents[1]
TREE = ast.parse((ROOT / "worker/qwen_diffusers_worker.py").read_text())
NAMES = {"_decode_image_field", "Req", "images", "health"}
module = ast.Module(body=[n for n in TREE.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in NAMES], type_ignores=[])
class FakeApp:
    def get(self, *a): return lambda f: f
    def post(self, *a): return lambda f: f
NS = dict(time=time, base64=base64, io=io, Image=Image, HTTPException=HTTPException, BaseModel=BaseModel, Field=Field,
          DEFAULT_STEPS=40, app=FakeApp(), _ready=True, _warm_error=None, _TE_GPU="1", NPU=0)
exec(compile(module, "worker-contract", "exec"), NS)
class Contract(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(NS['health']()['mode'], 'dual_card')
        NS['_TE_GPU']=''
        self.assertEqual(NS['health']()['te_npu'], 'cpu')
        NS['_TE_GPU']='1'
    def rejects(self, **kw):
        with self.assertRaises(HTTPException) as ex: NS['images'](NS['Req'](prompt='test', **kw))
        self.assertEqual(ex.exception.status_code, 400)
    def test_output_alignment(self):
        for size in ['0x1024','-32x1024','1040x1024','1023x1024','bad']: self.rejects(size=size)
    def test_reference_limits(self):
        self.rejects(image=[])
        self.rejects(image=['x']*6)
        self.rejects(image=['x']*2,condition_resolution=1024)
        self.rejects(image=['x'],condition_resolution=256)
    def test_n(self): self.rejects(n=2)
    def test_decode(self):
        b=io.BytesIO(); Image.new('RGB',(64,32)).save(b,format='PNG')
        self.assertEqual(NS['_decode_image_field']('data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()).size,(64,32))
    def test_bad_image(self):
        with self.assertRaises(ValueError): NS['_decode_image_field']('not-image')
    def test_portable_worker(self):
        source=(ROOT/'worker/qwen_diffusers_worker.py').read_text()
        self.assertNotIn('/data/image-gen',source)
        self.assertNotIn('/data/h3-image',source)
        self.assertIn('from rope_patch import',source)
        self.assertIn('127.0.0.1',source)
if __name__ == '__main__': unittest.main()