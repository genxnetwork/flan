"""Client input identity and early rejection of blank sample identifiers."""
import gzip
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import shutil

from flan.preprocess.downloader import SourceArgs, TGDownloader
from flan.preprocess.pgen import PgenCopy, PhenotypeExtractor
from flan.utils.cache import CacheArgs, FileCache


class SourceContractTests(unittest.TestCase):
    def test_changed_input_cannot_publish_a_copy_with_an_old_fingerprint(self):
        with tempfile.TemporaryDirectory() as root:
            prefix = Path(root) / 'input'
            for extension in ('.pgen', '.psam', '.pvar'):
                Path(str(prefix) + extension).write_bytes(b'original')
            source = PgenCopy(SourceArgs(link=str(prefix)))
            cache = FileCache(CacheArgs(Path(root) / 'cache', 1))
            expected = source.input_fingerprints()
            copyfile = shutil.copyfile

            def change_during_copy(original, destination):
                original.write_bytes(b'changed after fingerprinting')
                return copyfile(original, destination)

            with patch('flan.preprocess.pgen.shutil.copyfile', side_effect=change_during_copy):
                with self.assertRaisesRegex(ValueError, 'contents changed after fingerprinting'):
                    source.fit_transform(cache, expected_fingerprints=expected)
            self.assertFalse(cache.pfile_path().with_suffix('.pgen').exists())
            current = source.input_fingerprints()
            source.fit_transform(cache, expected_fingerprints=current)
            for extension, fingerprint in current.items():
                self.assertEqual(source._fingerprint(Path(str(cache.pfile_path()) + extension)), fingerprint)

    def test_fingerprint_tracks_each_file_at_an_unchanged_prefix(self):
        with tempfile.TemporaryDirectory() as root:
            prefix = Path(root) / 'input'
            for extension in ('.pgen', '.psam', '.pvar.zst'):
                Path(str(prefix) + extension).write_bytes(b'original')
            source = PgenCopy(SourceArgs(link=str(prefix)))
            original = source.input_fingerprints()
            self.assertEqual(set(original), {'.pgen', '.psam', '.pvar.zst'})
            for extension in original:
                path = Path(str(prefix) + extension)
                path.write_bytes(b'changed content')
                current = source.input_fingerprints()
                self.assertNotEqual(current[extension], original[extension])
                for other in original.keys() - {extension}:
                    self.assertEqual(current[other], original[other])
                path.write_bytes(b'original')

    def test_whitespace_only_iids_fail_input_validation(self):
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(Path(root) / 'cache', 1))
            for blank in ('  ', '\u00a0'):
                with self.subTest(iid=repr(blank)):
                    cache.pfile_path().with_suffix('.psam').write_text(f'#IID\tPopulation\n{blank}\tGBR\n')
                    with self.assertRaisesRegex(ValueError, 'sample IDs'):
                        PhenotypeExtractor().fit_transform(cache)
                    panel = Path(root) / 'panel.tsv'
                    panel.write_text(f'sample\tpop\n{blank}\tGBR\n')
                    with self.assertRaisesRegex(ValueError, 'Incomplete reference panel row'):
                        TGDownloader._validate_panel(panel)
                    vcf = Path(root) / 'reference.vcf.gz'
                    with gzip.open(vcf, 'wt') as output:
                        output.write(f'#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{blank}\n')
                        output.write('1\t1\trs1\tA\tG\t.\tPASS\t.\tGT\t0/1\n')
                    with self.assertRaisesRegex(ValueError, 'valid header'):
                        TGDownloader._validate_vcf(vcf)


if __name__ == '__main__':
    unittest.main()
