import unittest
from types import SimpleNamespace

import torch

from musclesinaction.models import modelemgtopose, modelposetoemg
from musclesinaction.pipeline import MyTrainPipeline


class TransformerDeviceTest(unittest.TestCase):
    def test_cpu_forward_and_backward(self):
        data = {
            '2dskeleton': torch.randn(2, 30, 25, 2),
            '3dskeleton': torch.randn(2, 30, 25, 3),
            'emg_values': torch.randn(2, 8, 30),
            'condval': torch.tensor([[0.2], [0.6]], dtype=torch.float64),
            'condvalbad': torch.tensor([[0.1], [0.3]], dtype=torch.float64),
        }
        for threed in ('False', 'True'):
            for predemg in ('False', 'True'):
                with self.subTest(threed=threed, predemg=predemg):
                    args = SimpleNamespace(threed=threed, predemg=predemg, modelname='transf')
                    module = modelposetoemg if predemg == 'True' else modelemgtopose
                    model = module.TransformerEnc(
                        threed=threed, num_tokens=50, dim_model=128, num_classes=20,
                        num_heads=4, classif=False, num_encoder_layers=1,
                        num_decoder_layers=1, dropout_p=0., device='cpu',
                        embedding=True, step=30,
                    )
                    pipeline = MyTrainPipeline(args, None, [model], torch.device('cpu'))
                    outputs, losses = pipeline(data, 0, 0)
                    if predemg == 'True':
                        self.assertEqual(outputs['emg_output'].shape, (2, 8, 30))
                    else:
                        width = 75 if threed == 'True' else 50
                        self.assertEqual(outputs['pose_output'].shape, (2, 30, width))
                    self.assertTrue(torch.isfinite(losses['bad_loss']))
                    losses['cross_ent'].backward()
                    self.assertTrue(torch.isfinite(model.conv1.weight.grad).all())
