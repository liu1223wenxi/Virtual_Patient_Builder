"""A multi-organ VTK scene that keeps every organ in the shared patient frame."""

from matplotlib.colors import to_rgb
import trimesh
import vtk

from mesh_processing import to_polydata
from mesh_viewer import MeshViewer


class OrganSceneViewer(MeshViewer):
    def __init__(self, records, unit_note):
        combined = trimesh.util.concatenate([record["display_mesh"] for record in records])
        super().__init__(combined, unit_note)
        self.renderer.RemoveActor(self.actor)
        self.records = records
        self.actors = {}
        for record in records:
            normals = vtk.vtkPolyDataNormals()
            normals.SetInputData(to_polydata(record["display_mesh"]))
            normals.SplittingOff()
            normals.ConsistencyOff()
            normals.AutoOrientNormalsOff()
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(normals.GetOutputPort())
            mapper.ScalarVisibilityOff()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*to_rgb(record["color"]))
            actor.GetProperty().SetInterpolationToPhong()
            actor.GetProperty().SetAmbient(0.2)
            actor.GetProperty().SetDiffuse(0.75)
            self.actors[record["name"]] = actor
            self.renderer.AddActor(actor)
        self.window.SetAlphaBitPlanes(1)
        self.renderer.SetUseDepthPeeling(1)
        self.renderer.SetMaximumNumberOfPeels(100)
        self.renderer.SetOcclusionRatio(0.1)

    def liver_transparency(self, enabled):
        self.actors["liver"].GetProperty().SetOpacity(0.35 if enabled else 1.0)

    def show_scene(self):
        translucent = [False]
        print("Organ controls:")
        for number, record in enumerate(self.records, start=1):
            print(f"  F{number}: show/hide {record['name']}")
        print("  F6: show all organs; F7: toggle liver transparency")

        def on_key(key):
            organ_keys = [f"F{n + 1}" for n in range(len(self.records))]
            if key in organ_keys:
                name = self.records[organ_keys.index(key)]["name"]
                actor = self.actors[name]
                actor.SetVisibility(not actor.GetVisibility())
            elif key == "F6":
                for actor in self.actors.values():
                    actor.SetVisibility(True)
            elif key == "F7":
                translucent[0] = not translucent[0]
                self.liver_transparency(translucent[0])
            else:
                return
            self.window.Render()

        self.show(key_callback=on_key, title="Virtual patient: five organs | RAS / mm")
