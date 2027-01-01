class_name Hole
extends RefCounted
## A hiding place with room for one survivor.

var cell: Vector2i
var occupant: Survivor = null


func _init(start_cell: Vector2i) -> void:
	cell = start_cell
