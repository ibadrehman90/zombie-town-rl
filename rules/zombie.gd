class_name Zombie
extends RefCounted
## Hunts survivors. Its behaviour is part of the rules: see town.gd.

var cell: Vector2i


func _init(start_cell: Vector2i) -> void:
	cell = start_cell
