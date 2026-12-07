"""Reject incomplete or ambiguous sample alignment before model fitting."""
from pathlib import Path
import tempfile
import unittest

import numpy

from flan.nn.loader import LocalDataLoader, load_phenotype, load_plink_pcs
from flan.utils.cache import CacheArgs, FileCache


class SampleAlignmentTests(unittest.TestCase):
    def test_requested_phenotypes_retain_order_ids_and_shared_classes(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'labels.tsv'
            path.write_text('IID\tancestry\n0001\tGBR\n0002\tYRI\n0003\tGBR\n')
            result = load_phenotype(path, encode=True, classes=['GBR', 'YRI'], keep_iids=['0002', '0001'])
            numpy.testing.assert_array_equal(result, [1, 0])
            with self.assertRaisesRegex(ValueError, 'missing from the phenotype'):
                load_phenotype(path, encode=True, keep_iids=['missing'])

    def test_requested_iids_are_unique_after_string_conversion(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'labels.tsv'
            path.write_text('IID\tancestry\n1\tGBR\n')
            for ids in ([1, '1'], [None], [' ']):
                with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, 'nonempty and unique'):
                    load_phenotype(path, encode=True, keep_iids=ids)

    def test_na_like_iids_are_literal_sample_ids(self):
        with tempfile.TemporaryDirectory() as root:
            labels, scores = Path(root) / 'labels.tsv', Path(root) / 'scores.tsv'
            labels.write_text('IID\tancestry\nNA\tGBR\nnull\tYRI\nnan\tGBR\nNaN\tYRI\n')
            scores.write_text('#IID\tPC1_AVG\nNaN\t4\nnan\t3\nnull\t2\nNA\t1\n')
            self.assertEqual(list(load_plink_pcs(scores, labels).index), ['NA', 'null', 'nan', 'NaN'])
            numpy.testing.assert_array_equal(
                load_phenotype(labels, encode=True, keep_iids=['nan', 'NA', 'null', 'NaN']), [0, 0, 1, 1])

    def test_missing_phenotypes_fail_before_vocabulary_encoding(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'labels.tsv'
            for missing in ('', 'NaN'):
                path.write_text(f'IID\tancestry\na\tGBR\nb\t{missing}\n')
                for classes in (None, ['GBR', 'YRI']):
                    with self.subTest(classes=classes, missing=missing), self.assertRaisesRegex(ValueError, 'Missing phenotype'):
                        load_phenotype(path, encode=True, classes=classes)

    def test_missing_duplicate_and_empty_iids_fail(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'table.tsv'
            for body in ('ancestry\nGBR\n', 'IID\tancestry\na\tGBR\na\tYRI\n',
                         'IID\tancestry\n\tGBR\n', 'IID\tancestry\n'):
                path.write_text(body)
                with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'IID'):
                    load_phenotype(path, encode=True)

    def test_pca_requires_exact_iid_membership_even_with_equal_counts(self):
        with tempfile.TemporaryDirectory() as root:
            scores, labels = Path(root) / 'scores.tsv', Path(root) / 'labels.tsv'
            scores.write_text('#IID\tPC1_AVG\na\t1\nb\t2\n')
            for body in ('IID\tancestry\na\tGBR\nc\tYRI\n', 'IID\tancestry\na\tGBR\n',
                         'IID\tancestry\na\tGBR\nb\tYRI\nc\tGBR\n'):
                labels.write_text(body)
                with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'IID mismatch'):
                    load_plink_pcs(scores, labels)

    def test_scores_reject_duplicate_ids_and_nonfinite_or_absent_features(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'scores.tsv'
            for body in ('#IID\tPC1_AVG\na\t1\na\t2\n', '#IID\tPC1_AVG\na\tNaN\n',
                         '#IID\tPC1_AVG\na\tinf\n', '#IID\tALLELE_CT\na\t2\n'):
                path.write_text(body)
                with self.subTest(body=body), self.assertRaises(ValueError):
                    load_plink_pcs(path)

    def test_local_loader_aligns_every_partition_by_phenotype_order(self):
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(Path(root), 1))
            cases = {'train': (['0001', '0002'], ['YRI', 'GBR'], [[1, 10], [2, 20]], [1, 0]),
                     'val': (['NA'], ['YRI'], [[3, 30]], [1]),
                     'test': (['test2', 'test1'], ['GBR', 'YRI'], [[4, 40], [5, 50]], [0, 1])}
            for part, (ids, labels, values, _) in cases.items():
                cache.phenotype_path(0, part).write_text('IID\tancestry\n' + ''.join(
                    f'{iid}\t{label}\n' for iid, label in zip(ids, labels)))
                cache.pca_path(0, part, 'sscore').write_text(
                    '#FID\tIID\tPC1_AVG\tPC2_AVG\n' + ''.join(
                        f'f\t{iid}\t{value[0]}\t{value[1]}\n' for iid, value in reversed(list(zip(ids, values)))))
            x, y = LocalDataLoader().load(cache, 0)
            for part, (_, _, values, encoded) in cases.items():
                numpy.testing.assert_array_equal(getattr(x, part), values)
                numpy.testing.assert_array_equal(getattr(y, part), encoded)

    def test_numeric_label_vocabulary_matches_raw_label_types(self):
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(Path(root), 1))
            cases = {'train': [('a', 20, 1), ('b', 10, 2)],
                     'val': [('v', 20, 3)], 'test': [('t1', 10, 4), ('t2', 20, 5)]}
            for part, rows in cases.items():
                cache.phenotype_path(0, part).write_text('IID\tlabel\n' + ''.join(f'{iid}\t{label}\n' for iid, label, _ in rows))
                cache.pca_path(0, part, 'sscore').write_text('#IID\tPC1_AVG\n' + ''.join(f'{iid}\t{value}\n' for iid, _, value in rows))
            _, y = LocalDataLoader().load(cache, 0)
            for part, expected in {'train': [1, 0], 'val': [1], 'test': [0, 1]}.items():
                numpy.testing.assert_array_equal(getattr(y, part), expected)


if __name__ == '__main__':
    unittest.main()
