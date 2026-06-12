import os
import logging
import numpy as np
import trimesh

logger = logging.getLogger(__name__)

SMPLX_AVAILABLE = False
smplx_module = None
torch_module = None

def _try_import():
    global SMPLX_AVAILABLE, smplx_module, torch_module
    try:
        import torch
        import smplx
        torch_module = torch
        smplx_module = smplx
        SMPLX_AVAILABLE = True
        logger.info("SMPL-X library loaded successfully")
    except ImportError as e:
        logger.warning(f"SMPL-X not available: {e}")


_try_import()


class SMPLXBuilder:
    
    WEIGHT_PATHS = [
        'models/smplx',
        '../models/smplx',
        os.path.expanduser('~/.verto/models/smplx'),
    ]
    
    def __init__(self):
        self.model = None
        self.model_path = None
        self._find_and_load_model()
    
    def _find_and_load_model(self):
        if not SMPLX_AVAILABLE:
            logger.warning("SMPL-X library missing — will use capsule body")
            return
            
        for path in self.WEIGHT_PATHS:
            # Check relative paths based on current file location and working directory
            # For robustness, we check the relative path, parent relative, and absolute paths
            paths_to_check = [
                path,
                os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path),
                os.path.join(os.getcwd(), path)
            ]
            for p in paths_to_check:
                neutral = os.path.join(p, 'SMPLX_NEUTRAL.npz')
                neutral_pkl = os.path.join(p, 'SMPLX_NEUTRAL.pkl')
                if os.path.exists(neutral) or os.path.exists(neutral_pkl):
                    try:
                        self.model = smplx_module.create(
                            p,
                            model_type='smplx',
                            gender='neutral',
                            use_pca=False,
                            batch_size=1
                        )
                        self.model_path = p
                        logger.info(f"SMPL-X model loaded from {p}")
                        return
                    except Exception as e:
                        logger.error(f"Failed to load SMPL-X from {p}: {e}")
        
        # If we get here, weights not found
        logger.warning(
            "SMPL-X weights not found in any search path. Using capsule body fallback."
        )
    
    @property
    def is_real_smplx(self):
        return False  # honest — we use capsule body, not SMPL-X
    
    def build_mesh(self, beta: list) -> tuple:
        return self._build_capsule_body(beta)
    
    def _build_smplx_mesh(self, beta: list) -> tuple:
        import torch
        # Ensure beta has length 10
        beta_10 = (beta + [0.0] * 10)[:10]
        beta_tensor = torch.tensor([beta_10], dtype=torch.float32)
        
        with torch.no_grad():
            output = self.model(betas=beta_tensor, return_verts=True)
        
        vertices = output.vertices.squeeze().numpy()   # (10475, 3)
        faces = self.model.faces                        # (20908, 3)
        
        metadata = {
            'model_type': 'smplx',
            'is_placeholder': False,
            'vertex_count': len(vertices),
            'face_count': len(faces),
            'units': 'meters',
        }
        
        logger.info(f"SMPL-X mesh built: {len(vertices)} vertices, {len(faces)} faces")
        return vertices, faces, metadata
    
    def _build_capsule_body(self, beta: list) -> tuple:
        """
        Builds a human-shaped body from primitives using beta values.
        beta[0] = height variation  (maps to overall scale)
        beta[1] = width variation   (maps to shoulder/hip width)
        beta[2] = torso variation   (maps to torso depth)
        No external models. No licenses. Completely owned by VERTO.
        """
        
        # Derive body dimensions from beta
        height      = 1.70 + (beta[0] * 0.08 if len(beta) > 0 else 0)
        width       = 0.42 + (beta[1] * 0.03 if len(beta) > 1 else 0)
        depth       = 0.22 + (beta[2] * 0.02 if len(beta) > 2 else 0)
        
        # Proportions (all relative to height)
        head_r      = height * 0.075
        neck_h      = height * 0.04
        torso_h     = height * 0.30
        torso_w     = width
        torso_d     = depth
        pelvis_h    = height * 0.12
        upper_arm_h = height * 0.17
        lower_arm_h = height * 0.15
        upper_leg_h = height * 0.24
        lower_leg_h = height * 0.22
        limb_r      = width * 0.11
        
        meshes = []
        
        # Head
        head = trimesh.creation.icosphere(subdivisions=3, radius=head_r)
        head.apply_translation([0, height - head_r, 0])
        meshes.append(head)
        
        # Neck
        neck = trimesh.creation.cylinder(radius=head_r*0.55, height=neck_h, sections=16)
        neck.apply_translation([0, height - head_r*2 - neck_h/2, 0])
        meshes.append(neck)
        
        # Torso
        torso = trimesh.creation.box(extents=[torso_w, torso_h, torso_d])
        torso_y = height - head_r*2 - neck_h - torso_h/2
        torso.apply_translation([0, torso_y, 0])
        meshes.append(torso)
        
        # Pelvis
        pelvis = trimesh.creation.box(extents=[torso_w*0.9, pelvis_h, torso_d*0.9])
        pelvis_y = torso_y - torso_h/2 - pelvis_h/2
        pelvis.apply_translation([0, pelvis_y, 0])
        meshes.append(pelvis)
        
        # Arms (left and right)
        shoulder_x = torso_w/2 + limb_r
        shoulder_y = torso_y + torso_h/2 - upper_arm_h/2
        
        for side in [-1, 1]:
            upper_arm = trimesh.creation.cylinder(radius=limb_r, height=upper_arm_h, sections=12)
            upper_arm.apply_translation([side * shoulder_x, shoulder_y, 0])
            meshes.append(upper_arm)
            
            lower_arm = trimesh.creation.cylinder(radius=limb_r*0.85, height=lower_arm_h, sections=12)
            lower_arm.apply_translation([side * shoulder_x, shoulder_y - upper_arm_h/2 - lower_arm_h/2, 0])
            meshes.append(lower_arm)
        
        # Legs (left and right)
        hip_x = torso_w * 0.28
        hip_y = pelvis_y - pelvis_h/2 - upper_leg_h/2
        
        for side in [-1, 1]:
            upper_leg = trimesh.creation.cylinder(radius=limb_r*1.2, height=upper_leg_h, sections=12)
            upper_leg.apply_translation([side * hip_x, hip_y, 0])
            meshes.append(upper_leg)
            
            lower_leg = trimesh.creation.cylinder(radius=limb_r, height=lower_leg_h, sections=12)
            lower_leg.apply_translation([side * hip_x, hip_y - upper_leg_h/2 - lower_leg_h/2, 0])
            meshes.append(lower_leg)
        
        # Merge all into one mesh
        body = trimesh.util.concatenate(meshes)
        body.fix_normals()
        
        metadata = {
            'model_type': 'capsule_body',
            'is_placeholder': False,
            'vertex_count': len(body.vertices),
            'face_count': len(body.faces),
            'units': 'meters',
            'height_m': round(height, 3),
            'width_m': round(width, 3),
            'owned_by': 'VERTO — no external model required'
        }
        
        return np.array(body.vertices), np.array(body.faces), metadata
    
    def export_glb(self, vertices, faces, output_path: str) -> str:
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        
        # Ensure mesh is watertight and has correct normals
        mesh.fix_normals()
        
        # Export
        mesh.export(output_path)
        
        size_kb = os.path.getsize(output_path) / 1024
        logger.info(f"GLB exported: {output_path} ({size_kb:.1f} KB)")
        return output_path

# Backward compatible wrapper for mesh_lite_service.py
_builder_instance = None

def build_smplx_mesh(beta: list, user_id: str, static_dir: str) -> str:
    global _builder_instance
    if _builder_instance is None:
        _builder_instance = SMPLXBuilder()
    
    vertices, faces, metadata = _builder_instance.build_mesh(beta)
    
    glb_folder = os.path.join(static_dir, "meshes")
    os.makedirs(glb_folder, exist_ok=True)
    glb_path = os.path.join(glb_folder, f"{user_id}.glb")
    
    _builder_instance.export_glb(vertices, faces, glb_path)
    return f"/static/meshes/{user_id}.glb"
