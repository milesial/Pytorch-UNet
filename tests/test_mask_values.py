from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from utils.data_loading import BasicDataset


class TestMaskValues(TestCase):
    def make_dataset(self, modes):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        images, masks = Path(temp.name) / 'images', Path(temp.name) / 'masks'
        images.mkdir()
        masks.mkdir()
        for i, mode in enumerate(modes):
            Image.new('RGB', (2, 2)).save(images / f'{i}.png')
            Image.new(mode, (2, 2), 'white').save(masks / f'{i}.png')

        with patch('utils.data_loading.Pool') as pool:
            pool.return_value.__enter__.return_value.imap = map
            return BasicDataset(images, masks)

    def test_mixed_mask_formats(self):
        for modes in [('L', 'RGB'), ('RGB', 'RGBA')]:
            with self.subTest(modes=modes), self.assertRaisesRegex(ValueError, 'Inconsistent mask channels'):
                self.make_dataset(modes)

    def test_consistent_mask_formats(self):
        for mode, expected in [('L', [255]), ('RGB', [[255, 255, 255]])]:
            with self.subTest(mode=mode):
                self.assertEqual(self.make_dataset([mode, mode]).mask_values, expected)
