import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from musclesinaction.vis.logvis import MyLogger


class LoggerRendererTest(unittest.TestCase):
    def make_logger(self):
        with patch.dict(sys.modules, {'musclesinaction.vis.renderer': None}):
            folder = tempfile.TemporaryDirectory()
            self.addCleanup(folder.cleanup)
            args = SimpleNamespace(log_path=folder.name, name='test', classif=False)
            with patch('logging.basicConfig'), patch('logging.FileHandler'):
                return MyLogger(args, args, context='train')

    def test_scalar_logging_without_renderer(self):
        logger = self.make_logger()
        logger.report_scalar('val/loss_total', 2.0)
        logger.report_scalar('val/loss_total', 4.0)
        self.assertEqual(logger.epoch_finished(0), 3.0)

    def test_renderer_created_once_per_logger(self):
        first, second = self.make_logger(), self.make_logger()
        renderer = Mock(side_effect=[object(), object()])
        module = SimpleNamespace(Renderer=renderer)
        with patch.dict(sys.modules, {'musclesinaction.vis.renderer': module}):
            self.assertIs(first.renderer, first.renderer)
            renderer.assert_called_once_with(resolution=(1080, 1920), orig_img=True, wireframe=False)
            self.assertIsNot(second.renderer, first.renderer)
            self.assertEqual(renderer.call_count, 2)

    def test_render_failure_is_not_hidden(self):
        logger = self.make_logger()
        module = SimpleNamespace(Renderer=Mock(side_effect=FileNotFoundError('model')))
        with patch.dict(sys.modules, {'musclesinaction.vis.renderer': module}):
            with self.assertRaises(FileNotFoundError):
                _ = logger.renderer
