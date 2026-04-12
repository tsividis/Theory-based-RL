''' 
The VGDL2 grammar. Details how to read a VGDL2 file description.
VGDL descriptions are parsed into JSON trees.
'''
grammar = '''
//LevelDescription
level: header instances
instances: "Instances" class_instances+
class_instances: name "{" instance_descs "}"
instance_descs: instance+
instance: vector ["->" alias] [":" props]
alias: name

// GameDescription
// ****************
game: header game_body
header: name [":" props]
game_body: (classes
	  | groups
	  | actionsets
	  | terminationrules
	  | rules)+

// Classes
// ****************
classes: "Classes" vgdlclasses
vgdlclasses: vgdlclass+
vgdlclass: class_desc ["{" vgdlclasses "}"]
class_desc: name [":" (prop|comp)+]
// ****************

// Groups
// ****************
groups: "Groups" group+
group: name ":" (prop|comp)+
// ****************

// ActionSets
// ****************
actionsets: "ActionSets" actionset+
actionset: name "{" mappings "}"
mappings: (mapping|mapping_start|mapping_end)+
mapping: key_inputs ">" actions
mapping_start: key_inputs "+>" actions
mapping_end: key_inputs ">+" actions
actions: action ("," action)*
key_inputs: key_input ("&" key_input)*
key_input: name
action: function
// ****************

// TerminationRules
// ****************
terminationrules: "TerminationRules" terminationrule+
terminationrule: conditions [">" effects]
// ****************

// Rules
// ****************
rules: "Rules" (rule|start_rule|end_rule)*
rule: conditions selector? ">" effects
start_rule: conditions selector? "+>" effects
end_rule: conditions selector? ">+" effects
conditions: condition ("&" condition)*
effects: effect ("," effect)*
condition: NEG? function
effect: function
selector: "=>" conditions

// ****************

props: prop+
prop: key "=" value
comps: comp+
comp: key "=" function

function: name params
params: "(" (param ("," param)*)? ")"
param: value | cmp | key
NEG: "~"

vector: "(" number ("," number)* ")"

value: number
     | bool
     | name
     | vector
     | "None" -> none

cmp: "="  -> eq
   | "<"  -> lt
   | ">"  -> gt
   | "!=" -> ne
   | ">=" -> ge
   | "<=" -> le

bool: "True"  -> true
  | "False" -> false

name: UCAMEL -> string
key: USCORE -> string
number: SIGNED_NUMBER

UCAMEL: /([A-Z]([a-zA-Z0-9])*)/
USCORE: /([a-z]([a-z_])*)/

COMMENT: "#"+ /./* NEWLINE

%import common.SIGNED_NUMBER
%import common.NEWLINE
%import common.WS

%ignore WS
%ignore COMMENT
%ignore NEWLINE
'''
