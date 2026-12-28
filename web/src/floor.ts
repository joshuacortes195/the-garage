import * as THREE from 'three';
import type { Room } from './room.ts';

// the mirror in the shop's sealed floor: draws the car once more from below, and the floor blends it in

export class Floor {
  private readonly seen = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 2 });
  private readonly eye = new THREE.PerspectiveCamera();
  private same = '';
  // a different car is in
  stale() { this.same = ''; }

  reflect(r: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera, w: number, h: number, dome: Room['dome'], always: boolean, extra: THREE.Object3D | null) {
    // nothing moved, so the last picture is still right
    const now = [w, h, ...camera.matrixWorld.elements, ...camera.projectionMatrix.elements].map((n) => n.toFixed(4)).join();
    if (now === this.same && !always) return;
    this.same = now;
    const { eye } = this, W = Math.ceil(w / 2), H = Math.ceil(h / 2), u = dome.material.uniforms, to = new THREE.Vector3(0, 0, -1).transformDirection(camera.matrixWorld);
    this.seen.setSize(W, H);
    // the same camera, upside down under the floor
    eye.position.set(camera.position.x, -camera.position.y, camera.position.z);
    eye.up.set(0, -1, 0);
    eye.lookAt(eye.position.x + to.x, eye.position.y - to.y, eye.position.z + to.z);
    eye.updateMatrixWorld();
    eye.projectionMatrix.copy(camera.projectionMatrix); eye.projectionMatrixInverse.copy(camera.projectionMatrixInverse);
    u.to.value.set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1).multiply(eye.projectionMatrix).multiply(eye.matrixWorldInverse);
    u.mirror.value = this.seen.texture; u.dot_.value.set(1 / W, 1 / H); u.shiny.value = 1;
    dome.visible = false; const was = extra?.visible; if (extra) extra.visible = false;
    r.setRenderTarget(this.seen); r.setClearColor(0, 0); r.clear(); r.render(scene, eye);
    dome.visible = true; if (extra) extra.visible = was!;
  }

  dispose() { this.seen.dispose(); }
}
