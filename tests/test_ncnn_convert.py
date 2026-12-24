import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from neocr.engines import ncnn_convert
from neocr.engines.ncnn_convert import Graph, fuse_attention, on_gpu, write_param
from neocr.engines.ncnn_graphs import _parse


def layer(kind, inputs, outputs, **params):
    return {'type': kind, 'name': outputs[0], 'inputs': inputs, 'outputs': outputs,
            'params': {key[1:]: value for key, value in params.items()}}


class ConvertTests(unittest.TestCase):
    def test_shared_blobs_are_split_and_outputs_keep_their_names(self):
        layers = [layer('Input', [], ['in0']), layer('Swish', ['in0'], ['a']),
                  layer('Split', ['a'], ['out0', 'b', 'c']), layer('BinaryOp', ['b', 'c'], ['out1'], _0='0')]
        with tempfile.TemporaryDirectory() as folder:
            write_param(Path(folder) / 'm.param', layers)
            header, written = _parse(Path(folder) / 'm.param')
        produced = [blob for item in written for blob in item['outputs']]
        read = [blob for item in written for blob in item['inputs']]
        self.assertEqual(header, f'{len(written)} {len(produced)}')
        self.assertEqual(len(read), len(set(read)))
        self.assertEqual({blob for blob in produced if blob not in read}, {'out0', 'out1'})

    def test_both_attention_forms_become_sdpa(self):
        start = [layer('Input', [], [name]) for name in ('q', 'k', 'v')]
        plain = start + [layer('MatMul', ['q', 'k'], ['s']), layer('Softmax', ['s'], ['w'], _0='2', _1='1'),
                         layer('MatMul', ['w', 'v'], ['out0'])]
        turned = start + [layer('MatMul', ['q', 'k'], ['s']), layer('BinaryOp', ['s'], ['t'], _0='2', _1='1', _2='0.5'),
                          layer('Softmax', ['t'], ['w'], _0='3', _1='1'), layer('MatMul', ['v', 'w'], ['out0'], _0='1')]
        for layers, scale, last in ((plain, '1.0', 'SDPA'), (turned, '0.5', 'Reshape')):
            fused = fuse_attention(layers)
            kinds = [item['type'] for item in fused]
            self.assertNotIn('MatMul', kinds)
            self.assertNotIn('Softmax', kinds)
            self.assertEqual(next(item for item in fused if item['type'] == 'SDPA')['params']['6'], scale)
            self.assertEqual((fused[-1]['type'], fused[-1]['outputs']), (last, ['out0']))

    def test_a_product_used_elsewhere_is_left_alone(self):
        layers = [layer('Input', [], [name]) for name in ('q', 'k', 'v')]
        layers += [layer('MatMul', ['q', 'k'], ['s']), layer('Softmax', ['s'], ['w'], _0='2', _1='1'),
                   layer('MatMul', ['w', 'v'], ['out0']), layer('Swish', ['w'], ['out1'])]
        self.assertEqual(fuse_attention(layers), layers)

    def test_squeeze_becomes_a_reshape(self):
        layers = [layer('Input', [], ['in0']), layer('Reshape', ['in0'], ['a'], _0='4', _1='3', _11='2', _2='1'),
                  dict(layer('Squeeze', ['a'], ['out0']), params={'-23303': '1,0'})]
        self.assertEqual(on_gpu(layers)[-1]['params'], {'6': '"0w,0h,0d"'})

    def test_graph_writes_tagged_weights_in_layer_order(self):
        graph = Graph()
        x = graph.linear(graph.input('in0'), np.ones((2, 3), np.float32), np.full(2, 5, np.float32))
        graph.output(graph.norm(x, np.full(2, 7, np.float32)), 'out0')
        with tempfile.TemporaryDirectory() as folder:
            graph.save(folder)
            values = np.fromfile(Path(folder) / 'model.bin', np.float32)
        self.assertEqual(values.tolist(), [0, *[1] * 6, 0, 5, 5, 7, 7])

    def test_a_failed_conversion_leaves_nothing_and_a_finished_one_is_reused(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(ncnn_convert, 'ROOT', Path(folder) / 'cache'):
            source = Path(folder) / 'model'
            source.write_bytes(b'1')

            def fail(work):
                raise RuntimeError('no memory')
            with self.assertRaises(RuntimeError):
                ncnn_convert.converted('engine', 'x', [source], fail)
            self.assertEqual(list((Path(folder) / 'cache' / 'engine').iterdir()), [])
            build = mock.Mock()
            for _ in range(2):
                ncnn_convert.converted('engine', 'x', [source], build)
            self.assertEqual(build.call_count, 1)
            source.write_bytes(b'22')
            ncnn_convert.converted('engine', 'x', [source], build)
            self.assertEqual(build.call_count, 2)

    def test_sweep_scores_each_page_with_the_choice_made_on_the_others(self):
        from neocr.benchmark import choose

        def pages(*errors):
            return [{'regions': {'errors': count, 'reference_characters': 10}} for count in errors]
        best, cer, unseen = choose([('a', pages(0, 5, 5)), ('b', pages(9, 1, 1))], 'regions')
        self.assertEqual((best, round(cer, 3)), (0, .333))
        self.assertEqual(round(unseen, 3), .633)


if __name__ == '__main__':
    unittest.main()
