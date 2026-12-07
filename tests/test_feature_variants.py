"""Blink sensitivity feature variants: channel subset, tanh soft clip and frozen config."""
from pathlib import Path
import json,sys,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from bigp3bci_swlda import fit_swlda,score_swlda,window_features
from bigp3bci_feature_variants import channel_feature_columns,robust_channel_scale,soft_clip,fit_swlda_on_columns


class FeatureVariantTests(unittest.TestCase):
 def setUp(self):
  self.v3=json.loads((ROOT/'configs/swlda_all_studyf.json').read_text())
  self.cfg=json.loads((ROOT/'configs/swlda_all_studyf_blink_sensitivity.json').read_text())

 def test_config_only_adds_variants_to_v3(self):
  added={'reference_experiment','purpose','variants','paired_comparisons'}
  self.assertEqual(set(self.cfg)-set(self.v3),added)
  for key,value in self.v3.items():
   if key!='experiment':self.assertEqual(self.cfg[key],value,key)
  self.assertNotEqual(self.cfg['experiment'],self.v3['experiment'])
  for name,v in self.cfg['variants'].items():
   self.assertEqual(v['base_policy'],'A');self.assertNotIn(name,self.cfg['strategies'])
  self.assertEqual(self.cfg['variants']['AT']['soft_clip']['multiplier'],3.0)

 def test_channel_columns_select_the_right_window_means(self):
  channels=self.cfg['features']['channels'];keep=self.cfg['variants']['A8']['channels']
  columns=channel_feature_columns(channels,keep,16)
  self.assertEqual(len(columns),128);self.assertTrue(np.all(np.diff(columns)>0))
  fs=256;rng=np.random.default_rng(1);epochs=rng.normal(size=(3,16,205))*1e-6
  full,_=window_features(epochs,fs,self.cfg['features'])
  positions=sorted(channels.index(c) for c in keep)
  expected=np.concatenate([full[:,p*16:(p+1)*16] for p in positions],axis=1)
  np.testing.assert_array_equal(full[:,columns],expected)
  self.assertNotIn(channels.index('EEG_F3')*16,columns);self.assertNotIn(channels.index('EEG_F4')*16,columns)
  with self.assertRaises(ValueError):channel_feature_columns(channels,['EEG_Fp1'],16)

 def test_soft_clip_bounds_and_near_identity(self):
  center=np.array([0.,5.]);scale=np.array([10.,20.])
  x=np.zeros((1,2,5));x[0,0]=[-1000,-1,0,1,1000];x[0,1]=[5,6,-500,505,1e6]
  y=soft_clip(x,center,scale)
  self.assertTrue((np.abs(y-center[None,:,None])<=scale[None,:,None]).all())
  np.testing.assert_allclose(y[0,0,1:4],[-1,0,1],rtol=.01)
  self.assertTrue(np.all(np.diff(soft_clip(np.linspace(-50,50,101)[None,None,:],np.zeros(1),np.ones(1)*10)[0,0])>0))
  np.testing.assert_allclose(y[0,0,0],-y[0,0,4])
  self.assertTrue(np.isnan(soft_clip(np.full((1,1,2),np.nan),np.zeros(1),np.ones(1))).all())
  with self.assertRaises(ValueError):soft_clip(x,center,np.array([1.,0.]))

 def test_robust_scale_ignores_rare_large_artifacts(self):
  rng=np.random.default_rng(2);x=rng.normal(0,10,size=(400,2,205))
  x[:20,0,:]+=300  # 5% of epochs with a blink-sized offset on channel 0
  center,sd=robust_channel_scale(x)
  self.assertLess(abs(sd[1]-10),.5);self.assertLess(sd[0],12.);self.assertLess(abs(center[0]),3.)
  with self.assertRaises(ValueError):robust_channel_scale(np.ones((4,1,10)))

 def test_subset_fit_equals_fit_on_subset_and_scores_full_width(self):
  rng=np.random.default_rng(3);x=rng.normal(size=(300,32))
  y=(x[:,5]-x[:,20]+rng.normal(size=300)>0).astype(int)
  columns=np.arange(16,32)
  wide=fit_swlda_on_columns(x,y,columns,self.cfg['swlda'])
  narrow=fit_swlda(x[:,columns],y,self.cfg['swlda'])
  self.assertEqual(wide['selected_features'],[int(columns[i]) for i in narrow['selected_features']])
  self.assertTrue(set(wide['selected_features'])<=set(columns.tolist()))
  self.assertTrue((wide['weights'][:16]==0).all())
  np.testing.assert_allclose(score_swlda(wide,x),score_swlda(narrow,x[:,columns]),rtol=1e-12,atol=1e-12)
  np.testing.assert_allclose(wide['train_mean'][columns],narrow['train_mean'])
  np.testing.assert_allclose(wide['train_scale'][columns],narrow['train_scale'])


if __name__=='__main__':unittest.main()
