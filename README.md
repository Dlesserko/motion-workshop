# Motion Workshop

Can a robot arm learn from a miss? Ask it to reach point **A**. If the fingertip ends up at **B**, keep the commands and teach the network how to reach **B**. Next time someone asks for a point near B, the arm already has a useful example.

**[Download the demo](https://github.com/Dlesserko/motion-workshop/archive/refs/heads/master.zip)** · [Watch the full replay](docs/motion-workshop.gif) · [Read the training code](learning.py)

Unzip the project and open **`viewer.html`** in a WebGL browser. The saved 3D experiment works offline without Python or a GPU for training. Open **`report.html`** to explore the learning curves.

![Two three-link arms reaching for the same red target through all 23 training stages](docs/motion-workshop.gif)

*Run 1, target 1. The left arm learns from the error relative to the original goal. The right arm learns from the point it actually reached. The replay shows all 23 saved stages from 0 to 268,800 attempts per method.*

## Results

In four of five paired runs, both networks reached an 80% hit rate for three consecutive evaluations. In those four pairs, goal relabeling reached that threshold **4.10× faster** by median paired time ratio. The fifth baseline run never confirmed the threshold. The experiment used 256 held-out targets and a 5 cm tolerance.

## Where the idea came from

I came up with the idea of turning a missed reach into a training example for the point the arm actually reached. I later found a closely related approach called Goal-Conditioned Supervised Learning (GCSL), described in [Learning to Reach Goals via Iterated Supervised Learning](https://arxiv.org/abs/1912.06088). Explore the [original GCSL project](https://github.com/dibyaghosh/gcsl) and its [demo notebook](https://github.com/dibyaghosh/gcsl/blob/cfae5609cee79e5a2228fb7653451023c41a64cb/GCSLDemo.ipynb).

## License

[MIT](LICENSE). Commercial use, modification and redistribution are welcome. Keep the copyright and license notices. The bundled Three.js library has its own [MIT notice](vendor/THREE-LICENSE.txt).
