"""Client input identity and early rejection of blank sample identifiers."""
import gzip
from pathlib import Path
import tempfile
import unittest

from flan.preprocess.downloader import SourceArgs, TGDownloader
from flan.preprocess.pgen import PgenCopy, PhenotypeExtractor
from flan.utils.cache import CacheArgs, FileCache


class SourceContractTests(unittest.TestCase):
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
