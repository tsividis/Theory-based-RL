import unittest
from vgtranspiler.engine.vgdl_object import VGDLObject
from vgtranspiler.transpiler import VGDLTranspiler, new_lexicon

class TestClasses(unittest.TestCase):
    def test_build_class(self):
        transpiler = VGDLTranspiler(new_lexicon())

        properties = {}
        new_class = transpiler._build_class(VGDLObject, 'Root', {}, {})

        print transpiler.lexicon.classes['Root']((0, 0), 0)

        self.assertEqual(new_class.__name__, 'Root')

if __name__ == '__main__':
    unittest.main()