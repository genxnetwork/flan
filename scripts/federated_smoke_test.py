"""Exercise real server/two-client preparation, FedAvg and local prediction."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from smoke_test import write_vcf


def free_ports():
    handles = []
    try:
        def reserve(port=0):
            handle = socket.socket()
            handle.bind(('127.0.0.1', port))
            handles.append(handle)
            return handle.getsockname()[1]
        qc = reserve()
        while True:
            pca = reserve()
            try:
                if pca == 65535:
                    continue
                reserve(pca + 1)
                break
            except OSError:
                continue
        model = reserve()
        return qc, pca, model
    finally:
        for handle in handles:
            handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--pca-method', choices=('pstack', 'pcov'), default='pstack')
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--disjoint-labels', action='store_true',
                        help='give each client only one population from the shared two-class vocabulary')
    options = parser.parse_args()
    if options.rounds < 1:
        parser.error('--rounds must be positive')
    root = (options.output_dir or Path(tempfile.mkdtemp(prefix='flan-federated-'))).resolve()
    if root.exists() and any(root.iterdir()):
        parser.error('--output-dir must be new or empty')
    root.mkdir(parents=True, exist_ok=True)
    binary = Path(sys.executable).parent
    flan, plink = str(binary / 'flan'), str(binary / 'plink2')
    environment = os.environ.copy()
    environment.update({'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'FLWR_TELEMETRY_ENABLED': '0',
                        'PATH': str(binary) + os.pathsep + environment.get('PATH', '')})
    qc, pca, model_port = free_ports()
    results = {'pca_method': options.pca_method, 'clients': 2, 'samples_per_client': 64,
               'variants': 512, 'rounds': options.rounds, 'local_epochs': 1,
               'disjoint_labels': options.disjoint_labels,
               'checks': [], 'outputs': {}}

    def setting(key, value):
        return f'{key}={json.dumps(str(value))}'

    common = [f'federation.qc_port={qc}', f'federation.pca_port={pca}', f'federation.port={model_port}',
              f'federation.pca_method={options.pca_method}', 'federation.classes=[GBR,YRI]',
              'federation.n_components=2', f'federation.rounds={options.rounds}',
              'federation.local_epochs=1', 'federation.timeout=60']
    server_settings = [*common, setting('cache.path', root / 'server-cache')]
    client_settings = []
    for index in range(2):
        prefix = root / f'node{index}'
        client_settings.append([*common, f'name=node{index}', setting('cache.path', root / f'node{index}-cache'),
                                setting('source.link', prefix), 'train.accelerator=cpu', 'train.batch_size=4',
                                'prune.r2_threshold=0.99', 'node.connect_iters=100', 'node.connect_timeout=0.2'])

    def save():
        (root / 'summary.json').write_text(json.dumps(results, indent=2))

    def env_for(name):
        env = environment.copy()
        env['MLFLOW_TRACKING_URI'] = (root / ('mlruns-' + name)).as_uri()
        return env

    def execute(name, command):
        print('Running', name, flush=True)
        started = time.monotonic()
        with (root / (name + '.log')).open('w') as output:
            result = subprocess.run(command, cwd=root, env=env_for(name), stdout=output,
                                    stderr=subprocess.STDOUT, timeout=300, check=False)
        results['checks'].append({'name': name, 'command': command, 'exit_code': result.returncode,
                                  'seconds': round(time.monotonic() - started, 2)})
        save()
        if result.returncode:
            raise RuntimeError(f'{name} failed; see {root / (name + ".log")}')

    def federation_phase(command, settings, port):
        jobs = []
        opened = []
        started = time.monotonic()
        try:
            def launch(name, invocation):
                print('Running', name, flush=True)
                output = (root / (name + '.log')).open('w')
                opened.append(output)
                process = subprocess.Popen(invocation, cwd=root, env=env_for(name), stdout=output,
                                           stderr=subprocess.STDOUT)
                jobs.append((name, invocation, process))
                return process
            server = launch('server-' + command, [flan, 'server', command, *server_settings])
            deadline = time.monotonic() + 30
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Server exited before listening; see its log')
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=0.2):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError('Server did not start listening within 30 seconds')
                    time.sleep(0.1)
            for index, overrides in enumerate(settings):
                launch(f'client{index}-{command}', [flan, 'client', command, *overrides])
            deadline = time.monotonic() + 300
            while any(process.poll() is None for _, _, process in jobs):
                failed = [name for name, _, process in jobs if process.poll() not in (None, 0)]
                if failed:
                    raise RuntimeError(f'Federated {command} failed: {failed}; see corresponding logs')
                if time.monotonic() > deadline:
                    raise TimeoutError(f'Federated {command} exceeded 300 seconds')
                time.sleep(0.1)
            for name, invocation, process in jobs:
                results['checks'].append({'name': name, 'command': invocation, 'exit_code': process.returncode})
                if process.returncode:
                    raise RuntimeError(f'{name} failed')
            results[command + '_seconds'] = round(time.monotonic() - started, 2)
            save()
        finally:
            for _, _, process in jobs:
                if process.poll() is None:
                    process.terminate()
            for _, _, process in jobs:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            for output in opened:
                output.close()

    for index in range(2):
        names = [f'node{index}_sample_{sample:03}' for sample in range(64)]
        vcf, prefix = root / f'node{index}.vcf.gz', root / f'node{index}'
        write_vcf(vcf, names, 41 + index)
        compressed = ['vzs'] if index else []
        execute(f'convert-node{index}', [plink, '--vcf', str(vcf), '--make-pgen', *compressed,
                                      '--out', str(prefix), '--memory', '640', '--threads', '1'])
        sample_path = Path(str(prefix) + '.psam')
        with sample_path.open() as source:
            rows = list(csv.DictReader(source, delimiter='\t'))
        fields = list(rows[0]) + ['Population']
        for offset, row in enumerate(rows):
            row['Population'] = ('GBR' if index == 0 else 'YRI') if options.disjoint_labels else ('GBR' if offset % 2 else 'YRI')
        with sample_path.open('w') as output:
            writer = csv.DictWriter(output, fields, delimiter='\t', lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)

    execute('server-check-config', [flan, 'server', 'prepare', '--check-config', *server_settings])
    execute('client-check-config', [flan, 'client', 'fit', '--check-config', *client_settings[0]])
    federation_phase('prepare', client_settings, qc)
    federation_phase('fit', client_settings, model_port)

    import torch
    def model_digest(path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        digest = hashlib.sha256()
        for name, value in checkpoint['state_dict'].items():
            digest.update(name.encode())
            digest.update(value.numpy().tobytes())
        return digest.hexdigest()
    caches = [root / 'server-cache', root / 'node0-cache', root / 'node1-cache']
    hashes = [model_digest(cache / 'checkpoints/fold_0/best_model.ckpt') for cache in caches]
    assert len(set(hashes)) == 1, 'server and clients must retain the same final aggregated weights'
    results['aggregated_models_match'] = True
    metadata = [json.loads((cache / '.federation.json').read_text()) for cache in caches]
    assert len({row['pca_hash'] for row in metadata}) == 1
    assert len({row['run_id'] for row in metadata}) == 1
    assert all(row['classes'] == ['GBR', 'YRI'] for row in metadata)
    results['reference_and_vocabulary_match'] = True
    assert all((cache / '.prepared.json').is_file() and (cache / '.fitted.json').is_file() for cache in caches)
    results['completion_markers_present'] = True
    assert not list((root / 'server-cache').rglob('*.pgen'))
    assert not list((root / 'server-cache').rglob('*.psam'))
    results['server_has_no_individual_genotype_files'] = True

    for index, count in ((0, 6), (1, 1)):
        names = [f'prediction_node{index}_{sample}' for sample in range(count)] if count > 1 else ['0001']
        vcf, prefix = root / f'prediction{index}.vcf.gz', root / f'prediction{index}'
        write_vcf(vcf, names, 71 + index)
        execute(f'convert-prediction{index}', [plink, '--vcf', str(vcf), '--make-pgen',
                                             '--out', str(prefix), '--memory', '640', '--threads', '1'])
        report_dir = root / f'report-node{index}'
        execute(f'predict-client{index}', [flan, 'client', 'predict', *client_settings[index],
                                          setting('predict.pfile', prefix), setting('predict.report_dir', report_dir)])
        with (report_dir / 'predictions.tsv').open() as source:
            rows = list(csv.DictReader(source, delimiter='\t'))
        assert [row.get('#IID', row.get('IID')) for row in rows] == names
        assert all(row['Ancestry'] in {'GBR', 'YRI'} for row in rows)
        assert not list((root / f'node{index}-cache').glob('prediction-*'))
        results['outputs'][f'node{index}'] = {'rows': len(rows), 'sample_ids_match': True,
                                           'labels_in_shared_classes': True}
    if os.name == 'posix':
        assert all(path.stat().st_mode & 0o077 == 0 for cache in caches for path in cache.rglob('*'))
        results['cache_permissions_private'] = True
    results['passed'] = True
    save()
    print('PASS: real server/two-client preparation, FedAvg and client prediction;', root, flush=True)


if __name__ == '__main__':
    main()
