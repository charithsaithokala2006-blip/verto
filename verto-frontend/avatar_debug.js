// avatar_debug.js — browser console diagnostic script
async function debugAvatarLoad() {
    const loader = new THREE.GLTFLoader();
    
    // Test 1: Can we fetch the file at all?
    const url = 'http://localhost:8000/static/meshes/test_user.glb';
    try {
        const resp = await fetch(url);
        console.log('GLB fetch status:', resp.status, resp.headers.get('content-type'));
    } catch (e) {
        console.error('GLB fetch failed completely. Check if backend is running:', e);
    }
    
    // Test 2: Does the GLB parse?
    loader.load(url, 
        (gltf) => {
            console.log('GLB loaded. Scene children:', gltf.scene.children.length);
            
            // Test 3: What's in the scene?
            gltf.scene.traverse(obj => {
                console.log('Object:', obj.type, obj.name, 
                    obj.isMesh ? `mesh vertices: ${obj.geometry?.attributes?.position?.count}` : '');
            });
            
            // Test 4: What's the bounding box?
            const box = new THREE.Box3().setFromObject(gltf.scene);
            const size = box.getSize(new THREE.Vector3());
            const center = box.getCenter(new THREE.Vector3());
            console.log('Bounding box size:', size);
            console.log('Bounding box center:', center);
            
            // Test 5: Is it inside the camera frustum?
            if (size.y < 0.1) {
                console.error('Avatar too small — scale issue. Multiply vertices by 100?');
            }
            if (center.y < -2 || center.y > 5) {
                console.error('Avatar out of camera view — position issue. Y center:', center.y);
            }
            
            // Test 6: Force add with debug material to bypass shader issues
            gltf.scene.traverse(obj => {
                if (obj.isMesh) {
                    obj.material = new THREE.MeshBasicMaterial({ 
                        color: 0xff0000, 
                        wireframe: true,
                        side: THREE.DoubleSide 
                    });
                    obj.visible = true;
                    obj.renderOrder = 999;
                }
            });
            
            // Find current scene instance or fallback to creating one
            let targetScene = window.scene;
            if (!targetScene) {
                console.warn("window.scene not found. Searching in active app module...");
            }
            
            gltf.scene.position.set(0, 0, 0); // ensure centered
            
            // Add to scene if possible
            if (window.scene) {
                window.scene.add(gltf.scene);
                console.log('Avatar added with debug material. You should see a red wireframe.');
            } else {
                console.error('Could not find window.scene in global context.');
            }
        },
        (progress) => console.log('Loading:', progress.loaded, '/', progress.total),
        (error) => console.error('GLB load error:', error)
    );
}

debugAvatarLoad();
