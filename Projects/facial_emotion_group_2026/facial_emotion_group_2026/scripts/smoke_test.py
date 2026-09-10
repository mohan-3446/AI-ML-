from src.model import build_sequential_cnn

m = build_sequential_cnn()
print('Model:', m.name)
print('Layers in Sequential CNN:', len(m.layers))
assert len(m.layers) == 13, len(m.layers)
assert m.input_shape == (None, 48, 48, 1)
assert m.output_shape == (None, 7)
print('PASS: 13-layer architecture, 48x48x1 input, 7-class output')
