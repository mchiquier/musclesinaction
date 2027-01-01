import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from musclesinaction.dataloader.data import MyMuscleDataset


class SubjectPathTest(unittest.TestCase):
    def test_subject_below_absolute_dataset_root(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            clip = root / 'MIADatasetOfficial' / 'train' / 'Subject5' / 'ElbowPunch' / '1014'
            clip.mkdir(parents=True)
            np.save(clip / 'emgvalues.npy', np.zeros((30, 8)))
            for name in ('joints2d', 'joints3d', 'predcam', 'origcam', 'bboxes',
                         'pose', 'joints2dsmpl', 'betas', 'verts'):
                np.save(clip / (name + '.npy'), np.zeros((30, 25, 3)))

            split = root / 'train.txt'
            split.write_text(str(clip) + '\n')
            dataset = MyMuscleDataset(split, None, 'train', percent=1, step=30,
                                      std='False', cond='True')
            sample = dataset[0]
            self.assertEqual(sample['condval'].item(), 0.5)
            self.assertEqual(sample['condvalbad'].item(), 0.6)
            self.assertEqual(sample['max'][0], 213)
            self.assertEqual(sample['min'][1], 1)
