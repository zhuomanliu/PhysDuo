// Studio reflection cards give the labelled metal meshes broad, readable highlights.
window.PhysDuoMaterials = (() => {
  const maps = new WeakMap();
  function reflections(renderer) {
    if (maps.has(renderer)) return maps.get(renderer).texture;
    const studio = new THREE.Scene();
    studio.background = new THREE.Color(.47, .47, .47);
    const geometry = new THREE.PlaneGeometry(1, 1);
    const cards = [];
    function card(x,y,z,width,height,level) {
      const material = new THREE.MeshBasicMaterial({color:new THREE.Color(level,level,level),side:THREE.DoubleSide});
      const panel = new THREE.Mesh(geometry, material);
      panel.position.set(x,y,z); panel.up.set(0,0,1); panel.lookAt(0,0,0);
      panel.scale.set(width,height,1); studio.add(panel); cards.push(material);
    }
    card(-3,-4,4, 6,3, 1.62);
    card(4,1,3, 1.6,6, 1.28);
    card(2,-4,.2, 4,2, .19);
    card(-2,3,-2, 6,3, .22);
    const generator = new THREE.PMREMGenerator(renderer);
    const target = generator.fromScene(studio, .025);
    generator.dispose(); geometry.dispose(); cards.forEach(m=>m.dispose());
    maps.set(renderer,target);
    return target.texture;
  }
  function surface(label,renderer) {
    if (label === 'metal') return {roughness:.44,metalness:.58,envMap:reflections(renderer),envMapIntensity:1.0};
    if (label === 'rubber') return {roughness:.91,metalness:0};
    return {roughness:.67,metalness:.01};
  }
  return {surface};
})();
