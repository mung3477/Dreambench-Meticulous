import json
import sqlite3
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from heldout_viewer import load_items, make_handler


class HeldoutViewerTest(unittest.TestCase):
    def test_evaluation_persists_history_and_separates_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / 'pairs.jsonl'
            manifest.write_text(json.dumps({'id': 'cat/asin/variation_1', 'split': 'test',
                                            'original_reference': '/ref.jpg', 'prompt': 'p'}) + '\n')
            items, paths = load_items(manifest, [root / 'base'])
            base_image = root / 'base/raw_meta_cat/asin/variation_1.png'
            base_image.parent.mkdir(parents=True)
            base_image.write_bytes(b'base')
            variants = {}
            for step in ('50', '100'):
                variants[('318', step)] = [root / step / reward for reward in ('metmag', 'dinov2')]
                for image_root in variants[('318', step)]:
                    image = image_root / 'raw_meta_cat/asin/variation_1.png'
                    image.parent.mkdir(parents=True)
                    image.write_bytes(b'image')
            db_path = root / 'ratings.sqlite3'
            handler = make_handler(items, paths, variants=variants, evaluation_db=db_path)
            server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f'http://127.0.0.1:{server.server_port}/evaluation'
                def post(step, choice):
                    payload = json.dumps({'index': 0, 'dataset': '318', 'step': step, 'choice': choice}).encode()
                    return urlopen(Request(url, data=payload, headers={'Content-Type': 'application/json'}))
                post('50', 'metmag').close()
                post('50', 'tie').close()
                post('100', 'dinov2').close()
                payload = json.dumps({'index': 0, 'dataset': '318', 'step': '50', 'comparison': 'original', 'choice': 'opponent'}).encode()
                urlopen(Request(url, data=payload, headers={'Content-Type': 'application/json'})).close()
                response = json.loads(urlopen(url + '?index=0&dataset=318&step=50').read())
                self.assertEqual(response['choice'], 'tie')
                self.assertTrue(response['available'])
                self.assertEqual(json.loads(urlopen(url + '?index=0&dataset=318&step=100').read())['choice'], 'dinov2')
                self.assertEqual(json.loads(urlopen(url + '?index=0&dataset=318&step=50&comparison=original').read())['choice'], 'original')
                unavailable = json.loads(urlopen(url + '?index=0&dataset=318&step=50&comparison=imagereward').read())
                self.assertFalse(unavailable['available'])
                payload = json.dumps({'index': 0, 'dataset': '318', 'step': '50', 'comparison': 'imagereward', 'choice': 'tie'}).encode()
                with self.assertRaises(HTTPError):
                    urlopen(Request(url, data=payload, headers={'Content-Type': 'application/json'}))
                with self.assertRaises(HTTPError):
                    post('500', 'tie')
                with self.assertRaises(HTTPError):
                    post('50', 'invalid')
                with sqlite3.connect(db_path) as db:
                    self.assertEqual(db.execute('SELECT choice FROM evaluations ORDER BY id').fetchall(),
                                     [('metmag',), ('tie',), ('dinov2',), ('original',)])
                # A new server handler reads the same persisted selections.
                self.assertTrue(db_path.is_file())
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_scale318_checkpoint_and_pair_count_routes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / 'pairs.jsonl'
            manifest.write_text(json.dumps({'id': 'cat/asin/variation_1', 'split': 'test',
                                            'original_reference': str(root / 'reference.jpg'), 'prompt': 'p'}) + '\n')
            items, paths = load_items(manifest, [root / 'base'])
            metmag, dino = root / 'metmag', root / 'dino'
            for directory, content in ((metmag, b'metmag'), (dino, b'dino')):
                target = directory / 'raw_meta_cat/asin/variation_1.png'
                target.parent.mkdir(parents=True)
                target.write_bytes(content)
            counts = {'318': {'metmag': 123, 'dinov2': 123}}
            server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(
                items, paths, variants={('318', '50'): [metmag, dino]}, pair_counts=counts))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f'http://127.0.0.1:{server.server_port}'
                page = urlopen(url).read().decode()
                self.assertIn('<option value="318">318</option>', page)
                self.assertIn('<option>150</option>', page)
                self.assertEqual(urlopen(url + '/image/0/2?dataset=318&step=50').read(), b'metmag')
                self.assertEqual(urlopen(url + '/image/0/3?dataset=318&step=50').read(), b'dino')
                self.assertEqual(json.loads(urlopen(url + '/pair-counts').read()), counts)
                with self.assertRaises(HTTPError) as error:
                    urlopen(url + '/image/0/2?dataset=64&step=50')
                self.assertEqual(error.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_checkpoint_pair_paths_and_unavailable_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / 'pairs.jsonl'
            manifest.write_text(json.dumps({'id': 'cat/asin/variation_1', 'split': 'test',
                                            'original_reference': '/ref.jpg', 'prompt': 'p'}) + '\n')
            items, paths = load_items(manifest, [])
            metmag, dino = root / 'metmag', root / 'dino'
            target = metmag / 'raw_meta_cat/asin/variation_1.png'
            target.parent.mkdir(parents=True)
            target.write_bytes(b'metmag-200')
            dino_target = dino / 'raw_meta_cat/asin/variation_1.png'
            dino_target.parent.mkdir(parents=True)
            dino_target.write_bytes(b'dino-200')
            server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(
                items, paths, labels=['MetMag DPO', 'DINO DPO'],
                variants={'200': [metmag, dino]}))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f'http://127.0.0.1:{server.server_port}/image/0'
                self.assertEqual(urlopen(url + '/0?step=200').read(), b'metmag-200')
                self.assertEqual(urlopen(url + '/1?step=200').read(), b'dino-200')
                for query in ('?step=100', '?step=../../etc'):
                    with self.assertRaises(HTTPError) as error:
                        urlopen(url + '/0' + query)
                    self.assertEqual(error.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_test_only_matching_and_missing_image(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / 'pairs.jsonl'
            rows = [{'id': 'cat/asin/variation_1', 'split': 'test', 'prompt': 'prompt',
                     'original_reference': str(root / 'ref.jpg')},
                    {'id': 'cat/other/variation_1', 'split': 'train'}]
            manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            (root / 'ref.jpg').write_bytes(b'reference')
            roots = [root / x for x in ('base', 'metmag', 'dino')]
            target = roots[1] / 'raw_meta_cat/asin/variation_1.png'
            target.parent.mkdir(parents=True)
            target.write_bytes(b'metmag')
            items, paths = load_items(manifest, roots)
            self.assertEqual([item['id'] for item in items], ['cat/asin/variation_1'])
            self.assertEqual(paths[0][2], target)
            server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(items, paths))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f'http://127.0.0.1:{server.server_port}'
                page = urlopen(url).read()
                self.assertIn(b'Held-out comparison', page)
                self.assertIn(b'addMagnifier(image,wrap,j===0?[]:generated)', page)
                self.assertEqual(urlopen(url + '/image/0/2').read(), b'metmag')
                with self.assertRaises(HTTPError) as error:
                    urlopen(url + '/image/0/3')
                self.assertEqual(error.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_invalid_id_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / 'pairs.jsonl'
            manifest.write_text(json.dumps({'id': '../x/y', 'split': 'test'}) + '\n')
            with self.assertRaisesRegex(ValueError, 'Invalid'):
                load_items(manifest, [Path(temp)] * 3)

    def test_validation_two_image_pair_ui(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / 'pairs.jsonl'
            manifest.write_text(json.dumps({'id': 'cat/asin/variation_2', 'split': 'val',
                                            'original_reference': '/ref.jpg', 'prompt': 'p'}) + '\n')
            items, paths = load_items(manifest, [], split='val')
            self.assertEqual(len(items), 1)
            roots = [root / 'metmag', root / 'dino']
            labels = ['MetMag DPO', 'DINO DPO']
            self.assertEqual(paths[0], [Path('/ref.jpg')])
            server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(items, paths, labels))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                page = urlopen(f'http://127.0.0.1:{server.server_port}').read().decode()
                self.assertIn('MetMag DPO', page)
                self.assertIn('DINO DPO', page)
                self.assertIn('repeat(2,minmax(0,1fr))', page)
                for step in ('50', '500'):
                    self.assertIn(f'<option>{step}</option>', page)
                self.assertIn('<option selected>200</option>', page)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == '__main__':
    unittest.main()
