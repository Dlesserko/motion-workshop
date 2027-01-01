(() => {
  'use strict';
  const T = globalThis.THREE;
  const up = new T.Vector3(0, 0, 1);
  const cylinderAxis = new T.Vector3(0, 1, 0);
  const palette = [
    0x294775, 0x346adc, 0x188ed0, 0x087d8d,
    0xe59a25, 0x06a58c, 0x1291a1, 0x386fbd, 0x765fc2
  ].map(c => new T.Color(c));
  const clamp = T.MathUtils.clamp;

  globalThis.ArmView = class ArmView {
    constructor(container) {
      this.container = container;
      this.onCamera = null;
      this.scene = new T.Scene();
      this.scene.background = new T.Color(0xf1f6fc);
      this.scene.fog = new T.Fog(this.scene.background, 2, 6);
      this.camera = new T.PerspectiveCamera(33, 1, 0.006, 40);
      this.camera.up.copy(up);
      this.focus = new T.Vector3();
      this.renderer = new T.WebGLRenderer({antialias: true, alpha: false});
      this.renderer.shadowMap.enabled = true;
      this.renderer.shadowMap.type = T.PCFSoftShadowMap;
      this.renderer.shadowMap.autoUpdate = false;
      this.canvas = this.renderer.domElement;
      Object.assign(this.canvas.style, {
        display: 'block', width: '100%', height: '100%',
        cursor: 'grab', touchAction: 'none', userSelect: 'none'
      });
      container.appendChild(this.canvas);
      this._studio();
      this._markers();
      this._arm(32);
      this._controls();
      this._resize = () => {
        const w = container.clientWidth, h = container.clientHeight;
        const ratio = Math.min(window.devicePixelRatio || 1, 2);
        if (!w || !h) { this.height = 0; return; }
        if (w === this.width && h === this.height && ratio === this.ratio) return;
        this.width = w;
        this.height = h;
        this.ratio = ratio;
        this.renderer.setPixelRatio(ratio);
        this.renderer.setSize(w, h, false);
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this._invalidate();
      };
      this.observer = new ResizeObserver(this._resize);
      this.observer.observe(container);
      window.addEventListener('resize', this._resize);
      this.reset();
      this._resize();
    }

    _studio() {
      this.scene.add(new T.HemisphereLight(0xf5faff, 0xc3d0e7, 1.65));
      const key = this.key = new T.DirectionalLight(0xfff5e5, 2.45);
      key.position.set(-1.3, -2.7, 4.8);
      key.target.position.set(0.35, 0, 0.3);
      key.castShadow = true;
      Object.assign(key.shadow.camera, {left: -2, right: 2, bottom: -2, top: 2, near: 1, far: 10});
      key.shadow.camera.updateProjectionMatrix();
      key.shadow.mapSize.set(1024, 1024);
      key.shadow.bias = -0.00015;
      key.shadow.normalBias = 0.002;
      const rim = new T.DirectionalLight(0xd8f2ff, 1.65);
      rim.position.set(1, 3, 2);
      this.scene.add(key, key.target, rim);

      const floor = new T.Mesh(
        new T.PlaneGeometry(30, 30),
        new T.MeshStandardMaterial({color: 0xc1ccda, roughness: 1})
      );
      floor.receiveShadow = true;
      this.scene.add(floor);
      // Mark the fixed shoulder axis. The dashed projection is not a collider.
      const axis = new T.Line(
        new T.BufferGeometry().setFromPoints([new T.Vector3(0,0,.001),new T.Vector3(0,0,.25)]),
        new T.LineDashedMaterial({color:0x385779,dashSize:.015,gapSize:.01}));
      axis.computeLineDistances();
      const origin = new T.Mesh(new T.RingGeometry(.045,.054,48),
        new T.MeshBasicMaterial({color:0x6987a5, side:T.DoubleSide}));
      origin.position.z=.001;
      this.scene.add(axis,origin);
      // Grid units are metres. Fade the grid at a distance to suppress moiré.
      for (const [divisions, opacity, z] of [[100, 0.19, 0.0003], [20, 0.28, 0.0006]]) {
        const grid = new T.GridHelper(10, divisions, 0x597696, 0x7d99b6);
        grid.rotation.x = Math.PI / 2;
        grid.position.z = z;
        Object.assign(grid.material, {transparent: true, opacity, depthWrite: false});
        this.scene.add(grid);
      }
    }

    _arm(capacity) {
      const mat = this.rodMaterial ||= new T.MeshStandardMaterial({roughness: 0.38, metalness: 0.08});
      const batch = (old, geometry, count) => {
        if (old) {
          this.scene.remove(old);
          old.dispose();
        }
        const mesh = new T.InstancedMesh(geometry, mat, count);
        mesh.setColorAt(0, palette[0]);
        mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
        mesh.instanceColor.setUsage(T.DynamicDrawUsage);
        mesh.castShadow = mesh.receiveShadow = true;
        mesh.frustumCulled = false;
        mesh.count = 0;
        this.scene.add(mesh);
        return mesh;
      };
      this.rods = batch(this.rods, this.rods?.geometry || new T.CylinderGeometry(1, 1, 1, 32, 1, true), capacity);
      this.ends = batch(this.ends, this.ends?.geometry || new T.SphereGeometry(1, 32, 20), 2 * capacity);
      this.capacity = capacity;
    }

    _markers() {
      const ring = (radius, thickness, color, opacity, overlay) => {
        const mesh = new T.Mesh(new T.RingGeometry(radius - thickness, radius, 72),
          new T.MeshBasicMaterial({color, transparent: true, opacity, side: T.DoubleSide,
            depthWrite: false, depthTest: !overlay}));
        mesh.renderOrder = overlay ? 3 : 1;
        return mesh;
      };
      this.goal = new T.Group();
      this.goal.add(new T.Mesh(new T.SphereGeometry(0.021, 32, 24),
        new T.MeshStandardMaterial({color: 0xff372e, emissive: 0xec261d, emissiveIntensity: 0.35, transparent:true, opacity:.8, roughness: 0.32})));
      this.halo = ring(0.051, 0.005, 0xff3d35, 0.94, true);
      this.goal.add(this.halo);
      this.footprint = ring(0.053, 0.005, 0xf25b4b, 0.65, false);
      this.wrist = ring(0.022, 0.005, 0x162d51, 0.92, true);
      const line = new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3()]);
      this.error = new T.Line(line, new T.LineDashedMaterial({
        color: 0xe73e35, dashSize: 0.015, gapSize: 0.009, transparent: true,
        opacity: 0.94, depthWrite: false, depthTest: false
      }));
      this.error.renderOrder = 2;
      this.error.frustumCulled = false;
      line.setAttribute('lineDistance', new T.Float32BufferAttribute([0, 0], 1));
      this.goal.visible = this.footprint.visible = this.wrist.visible = this.error.visible = false;
      this.scene.add(this.goal, this.footprint, this.wrist, this.error);
    }

    show(segments, target = null, base = null) {
      if (segments.length > this.capacity) this._arm(Math.max(segments.length, this.capacity * 2));
      const a = new T.Vector3(), b = new T.Vector3(), dir = new T.Vector3();
      const transform = new T.Object3D();
      let n = 0, m = 0;
      for (const s of segments) {
        a.fromArray(s);
        b.fromArray(s, 3);
        const r = s[6], color = palette[s[7]] || palette[0];
        dir.subVectors(b, a);
        const len = dir.length();
        // A unit-height cylinder spans the two sphere centres, without scaling the caps.
        if (len > 0) {
          transform.position.lerpVectors(a, b, 0.5);
          transform.quaternion.setFromUnitVectors(cylinderAxis, dir.multiplyScalar(1 / len));
          transform.scale.set(r, len, r);
          transform.updateMatrix();
          this.rods.setMatrixAt(n, transform.matrix);
          this.rods.setColorAt(n++, color);
        }
        transform.quaternion.identity();
        transform.scale.setScalar(r);
        for (const p of len > 0 ? [a, b] : [a]) {
          transform.position.copy(p);
          transform.updateMatrix();
          this.ends.setMatrixAt(m, transform.matrix);
          this.ends.setColorAt(m++, color);
        }
      }
      this.rods.count = n;
      this.ends.count = m;
      for (const mesh of [this.rods, this.ends]) {
        mesh.instanceMatrix.needsUpdate = mesh.instanceColor.needsUpdate = true;
      }
      this.goal.visible = this.footprint.visible = !!target;
      this.wrist.visible = this.error.visible = !!(base && target);
      if (target) {
        this.goal.position.fromArray(target);
        this.footprint.position.set(target[0], target[1], 0.001);
        if (base) {
          this.wrist.position.fromArray(base);
          const {position, lineDistance} = this.error.geometry.attributes;
          position.setXYZ(0, ...base);
          position.setXYZ(1, ...target);
          lineDistance.setX(1, this.wrist.position.distanceTo(this.goal.position));
          position.needsUpdate = lineDistance.needsUpdate = true;
        }
      }
      this.renderer.shadowMap.needsUpdate = true;
      this._invalidate();
    }

    reset() {
      this.setCamera({focus: [0.46, 0, 0.45], yaw: 0.36, pitch: 0.29, zoom: 1});
      this.onCamera?.(this.cameraState());
    }

    cameraState() {
      return {focus: this.focus.toArray(), yaw: this.yaw, pitch: this.pitch, zoom: this.zoom};
    }

    setCamera({focus, yaw, pitch, zoom}) {
      this.focus.fromArray(focus);
      this.yaw = yaw;
      this.pitch = pitch;
      this.zoom = zoom;
      this._invalidate();
    }

    _height() {
      return Math.max(1.57, 1.81 / this.camera.aspect) / this.zoom;
    }

    _invalidate() {
      if (this.frame || this.closed) return;
      this.frame = requestAnimationFrame(() => {
        this.frame = 0;
        if (!this.height || !this.container.clientWidth || !this.container.clientHeight) return;
        const {yaw, pitch, camera} = this;
        const distance = this._height() / (2 * Math.tan(camera.fov * Math.PI / 360));
        camera.position.set(Math.sin(yaw) * Math.cos(pitch), -Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch));
        camera.position.multiplyScalar(distance).add(this.focus);
        camera.lookAt(this.focus);
        camera.far = Math.max(40, distance + 25);
        camera.updateProjectionMatrix();
        this.scene.fog.near = distance + 0.92;
        this.scene.fog.far = distance + 3.4;
        this.halo.quaternion.copy(camera.quaternion);
        this.wrist.quaternion.copy(camera.quaternion);
        this.renderer.render(this.scene, camera);
      });
    }

    _pan(dx, dy, units) {
      const s = Math.sin(this.yaw), c = Math.cos(this.yaw), h = Math.sin(this.pitch);
      this.focus.x += (-dx * c - dy * s * h) * units;
      this.focus.y += (-dx * s + dy * c * h) * units;
      this.focus.z += dy * Math.cos(this.pitch) * units;
    }

    _controls() {
      const canvas = this.canvas, pointers = new Map();
      this.events = new AbortController();
      const listen = (name, fn) => canvas.addEventListener(name, fn, {passive: false, signal: this.events.signal});
      const changed = () => {
        this._invalidate();
        this.onCamera?.(this.cameraState());
      };
      const zoomAt = (x, y, factor) => {
        const before = this._height(), rect = canvas.getBoundingClientRect();
        this.zoom = clamp(this.zoom * factor, 0.18, 30);
        this._pan(x - rect.left - rect.width / 2, y - rect.top - rect.height / 2,
          (this._height() - before) / rect.height);
      };
      listen('contextmenu', e => e.preventDefault());
      listen('wheel', e => {
        e.preventDefault();
        const pixels = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? this.height : 1);
        zoomAt(e.clientX, e.clientY, Math.exp(-pixels * 0.00135));
        changed();
      });
      listen('pointerdown', e => {
        e.preventDefault();
        canvas.setPointerCapture(e.pointerId);
        pointers.set(e.pointerId, {x: e.clientX, y: e.clientY, pan: e.button !== 0 || e.shiftKey});
        canvas.style.cursor = 'grabbing';
      });
      listen('pointermove', e => {
        const p = pointers.get(e.pointerId);
        if (!p) return;
        const dx = e.clientX - p.x, dy = e.clientY - p.y;
        if (!dx && !dy) return;
        const units = this._height() / this.height;
        if (pointers.size === 2) {
          const other = [...pointers.values()].find(q => q !== p);
          const first = Math.hypot(p.x - other.x, p.y - other.y);
          const next = Math.hypot(e.clientX - other.x, e.clientY - other.y);
          this._pan(dx / 2, dy / 2, units);
          if (first > 1 && next > 1) zoomAt((e.clientX + other.x) / 2, (e.clientY + other.y) / 2, next / first);
        } else if (p.pan || e.shiftKey) {
          this._pan(dx, dy, units);
        } else {
          this.yaw -= dx * 0.007;
          this.pitch = clamp(this.pitch + dy * 0.007, -1.565, 1.565);
        }
        p.x = e.clientX;
        p.y = e.clientY;
        changed();
      });
      const release = e => {
        pointers.delete(e.pointerId);
        if (!pointers.size) canvas.style.cursor = 'grab';
      };
      for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) listen(name, release);
    }

    dispose() {
      if (this.closed) return;
      this.closed = true;
      cancelAnimationFrame(this.frame);
      this.events.abort();
      this.observer.disconnect();
      window.removeEventListener('resize', this._resize);
      const resources = new Set();
      this.scene.traverse(obj => {
        if (obj.geometry) resources.add(obj.geometry);
        if (obj.material) resources.add(obj.material);
        if (obj.isInstancedMesh) resources.add(obj);
      });
      for (const resource of resources) resource.dispose();
      this.key.shadow.dispose();
      this.renderer.dispose();
      this.canvas.remove();
    }
  };
})();
