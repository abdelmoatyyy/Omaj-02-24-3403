// 3D view of the four label probabilities.
// Four probabilities that sum to 1 are exactly a point inside a tetrahedron with one label at each corner.
// Forward and backward sit on opposite sides of a mirror plane, so swapping the phrases is a reflection.
import * as T from "./vendor/three.bundle.js";

const R = 1.9, k = Math.SQRT1_2;
const CORNERS = [[0, 1, k], [-1, 0, -k], [1, 0, -k], [0, -1, k]].map(([x, y, z]) => new T.Vector3(x, y, z).multiplyScalar(R));   // EQ, FWD, BWD, NEG
const COLORS = ["#e0a100", "#d4286e", "#1769d2", "#5d6b7e"].map((c) => new T.Color(c));
const INK = 0x17305c;

export function createScene(host, cornerLabels, onHover) {
  let renderer;
  try { renderer = new T.WebGLRenderer({ antialias: true, alpha: true }); } catch { return null; }
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  host.append(renderer.domElement);

  const scene = new T.Scene(), camera = new T.PerspectiveCamera(32, 1, 0.1, 50);
  camera.position.set(2.3, 1.5, 8.4);
  scene.add(new T.HemisphereLight(0xffffff, 0x9db8cc, 2.2));
  const sun = new T.DirectionalLight(0xffffff, 2.4); sun.position.set(3, 6, 5); scene.add(sun);

  // glass body, edges and corners
  const body = new T.BufferGeometry();
  const f = (a, b, c) => [a, b, c].flatMap((i) => CORNERS[i].toArray());
  body.setAttribute("position", new T.Float32BufferAttribute([...f(0, 1, 2), ...f(0, 2, 3), ...f(0, 3, 1), ...f(1, 3, 2)], 3));
  body.computeVertexNormals();
  scene.add(new T.Mesh(body, new T.MeshStandardMaterial({ color: 0xffffff, transparent: true, opacity: 0.2, side: T.DoubleSide, depthWrite: false, roughness: 0.2 })));
  const up = new T.Vector3(0, 1, 0);
  for (let i = 0; i < 4; i++) {
    const ball = new T.Mesh(new T.SphereGeometry(0.1, 32, 20), new T.MeshStandardMaterial({ color: COLORS[i], roughness: 0.35 }));
    ball.position.copy(CORNERS[i]); scene.add(ball);
    for (let j = i + 1; j < 4; j++) {
      const d = CORNERS[j].clone().sub(CORNERS[i]), rod = new T.Mesh(new T.CylinderGeometry(0.014, 0.014, d.length(), 10), new T.MeshStandardMaterial({ color: INK }));
      rod.position.copy(CORNERS[i]).addScaledVector(d, 0.5); rod.quaternion.setFromUnitVectors(up, d.normalize()); scene.add(rod);
    }
  }
  // mirror plane between forward and backward: the triangle EQ, NEG, midpoint of FWD-BWD
  const mid = CORNERS[1].clone().add(CORNERS[2]).multiplyScalar(0.5), mirror = new T.BufferGeometry();
  mirror.setAttribute("position", new T.Float32BufferAttribute([...CORNERS[0].toArray(), ...CORNERS[3].toArray(), ...mid.toArray()], 3));
  const mirrorMat = new T.MeshBasicMaterial({ color: INK, transparent: true, opacity: 0.07, side: T.DoubleSide, depthWrite: false });
  scene.add(new T.Mesh(mirror, mirrorMat));

  // one ball per phrase pair
  const MAX = 600, balls = new T.InstancedMesh(new T.SphereGeometry(0.042, 18, 12), new T.MeshStandardMaterial({ roughness: 0.4 }), MAX);
  balls.instanceMatrix.setUsage(T.DynamicDrawUsage); balls.frustumCulled = false; scene.add(balls);
  let from = [], to = [], now = [], start = 0, moving = false, hover = null;
  const dummy = new T.Object3D(), DURATION = calm ? 1 : 1400;
  const noise = (i, s) => { const v = Math.sin(i * 127.1 + s * 311.7) * 43758.5453; return (v - Math.floor(v) - 0.5) * 0.11; };   // small fixed shift against overlaps
  const place = (p, i) => {
    const v = new T.Vector3(); p.forEach((w, c) => v.addScaledVector(CORNERS[c], w * 0.95));
    return v.add(new T.Vector3(noise(i, 1), noise(i, 2), noise(i, 3)));
  };
  function write() {
    now.forEach((v, i) => { dummy.position.copy(v); dummy.scale.setScalar(i === hover ? 2 : 1); dummy.updateMatrix(); balls.setMatrixAt(i, dummy.matrix); });
    balls.instanceMatrix.needsUpdate = true; balls.computeBoundingSphere();
  }
  function show(points, view, instant) {
    to = points.map((p, i) => place(p[view], i));
    from = now.length === to.length ? now.map((v) => v.clone()) : to.map((v) => v.clone());
    balls.count = points.length;
    points.forEach((p, i) => balls.setColorAt(i, COLORS[p.y])); balls.instanceColor.needsUpdate = true;
    if (instant || calm) { now = to.map((v) => v.clone()); moving = false; write(); } else { now = from.map((v) => v.clone()); start = performance.now(); moving = true; }
    hover = null; onHover(null); dirty = true;
  }

  const controls = new T.OrbitControls(camera, renderer.domElement);
  Object.assign(controls, { enableZoom: false, enablePan: false, enableDamping: !calm, autoRotate: !calm, autoRotateSpeed: 0.7, minPolarAngle: 0.5, maxPolarAngle: 2.6 });
  renderer.domElement.style.touchAction = "pan-y";           // a vertical swipe scrolls the page, a horizontal one turns the shape
  controls.addEventListener("start", () => { controls.autoRotate = false; });
  let dirty = true; controls.addEventListener("change", () => { dirty = true; });

  const ray = new T.Raycaster(), mouse = new T.Vector2();
  function pick(e) {
    if (moving) return;
    const b = renderer.domElement.getBoundingClientRect();
    mouse.set(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const id = ray.intersectObject(balls)[0]?.instanceId ?? null;
    if (id !== hover) { hover = id; write(); dirty = true; }
    if (id != null) controls.autoRotate = false;
    onHover(id, e.clientX, e.clientY);
  }
  renderer.domElement.addEventListener("pointermove", (e) => { if (!e.buttons) pick(e); });
  renderer.domElement.addEventListener("click", pick);
  renderer.domElement.addEventListener("pointerleave", () => { if (hover != null) { hover = null; write(); dirty = true; } onHover(null); });

  function resize() {
    const w = host.clientWidth, h = host.clientHeight, wide = innerWidth > 860;
    renderer.setSize(w, h); camera.aspect = w / h;
    // on wide screens the text is on the left, so the shape moves to the right part
    if (wide) camera.setViewOffset(w, h, -w * 0.22, 0, w, h); else camera.clearViewOffset();
    const room = wide ? (w * 0.54) / h : w / h;
    camera.fov = 2 * Math.atan(Math.tan(T_RAD(16)) * Math.max(1.12, (wide ? 1.22 : 1.5) / room)) * 180 / Math.PI;
    camera.updateProjectionMatrix(); dirty = true;
  }
  const T_RAD = (d) => (d * Math.PI) / 180;
  new ResizeObserver(resize).observe(host); resize();

  let visible = true;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(host);
  const v = new T.Vector3();
  renderer.setAnimationLoop((t) => {
    if (!visible) return;
    controls.update();
    if (moving) {
      const s = Math.min(1, (t - start) / DURATION), e = s < 0.5 ? 4 * s ** 3 : 1 - (-2 * s + 2) ** 3 / 2;
      now.forEach((p, i) => p.lerpVectors(from[i], to[i], e));
      mirrorMat.opacity = 0.07 + 0.25 * Math.sin(Math.PI * s);
      if (s === 1) moving = false;
      write(); dirty = true;
    }
    if (!dirty) return;
    dirty = false;
    renderer.render(scene, camera);
    const screen = (p) => { v.copy(p).project(camera); return [((v.x + 1) / 2) * host.clientWidth, ((1 - v.y) / 2) * host.clientHeight]; };
    const [cx, cy] = screen(new T.Vector3());
    cornerLabels.forEach((el) => {
      // push the label outwards from the centre, far enough to clear the corner ball
      const [px, py] = screen(CORNERS[el.dataset.label]), d = Math.hypot(px - cx, py - cy) || 1, ux = (px - cx) / d, uy = (py - cy) / d;
      const gap = 24 + Math.abs(ux) * el.offsetWidth / 2 + Math.abs(uy) * 8, half = el.offsetWidth / 2 + 6;
      const x = host.offsetLeft + Math.min(host.clientWidth - half, Math.max(half, px + ux * gap)), y = host.offsetTop + py + uy * gap;
      el.style.transform = `translate(${x}px,${y}px) translate(-50%,-50%)`; el.style.visibility = "visible";
    });
  });
  return { show };
}
