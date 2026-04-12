'''
This does one thing -- it parses some arguments. 
'''
class VGDLObject(object):
	@classmethod
	def parse_arg(self, lexicon, vgdl_arg):
		return lexicon.collections[vgdl_arg]

	def __str__(self):
		return '<class VGDLObject>'

	def __repr__(self):
		return '<class VGDLObject>'