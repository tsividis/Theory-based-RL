# Human-level learning of complex novel tasks as theory-based modelling, exploration and planning (Tsividis et al., 2026)

This repository contains the code, data, and analysis for:

**“Human-level learning of complex novel tasks as theory-based modelling, exploration and planning”**  
Tsividis P. et al., *Philosophical Transactions of the Royal Society A*, 2026.  
https://doi.org/10.1098/rsta.2024.0529

It includes an implementation of the EMPA agent, along with the resources required to reproduce the experiments in the paper.

The codebase allows the EMPA agent to be run on specified games in both the GVGAI and Atari environments. During execution, the program reports whether the agent is planning or acting, the current step number, and the outcome of each episode.

---

## Environment
- We provide a containerized setup to run EMPA.
- EMPA requires Python 2.7 (now end-of-life), so we strongly recommend using the provided Docker environment.

---

## Requirements
For environment specifications, see:
- `environment/vgdl.yml`
- `environment/atari.yml`

---

## Install

```bash
docker build --platform=linux/amd64 -t empa .

docker run --platform=linux/amd64 -it --rm \
  -v "$PWD":/app \
  -w /app \
  empa bash
```

---

## Usage (Atari)

The program reports whether the agent is planning or acting, the step number, and the result of each episode.

First, build the engine:
```bash
bash make_atari.sh
```

For a quick start:
```bash
bash run
```

To parameterize an experiment:
```bash
cd /VGTranspiler
```

```python
python run.py --_game_name="Pong" --_timesteps=30000 --_seed=0 --_tag='demo' --make_movie=True
```

### Parameters
- `game_name`: str  
  Select among: `Pong`, `Breakout`, `Carnival`, `Freeway`, `Spaceinvaders`
- `timesteps`: int  
  Number of steps in the experiment
- `seed`: int  
  Random seed
- `_tag`: str  
  Identifier for the experiment
- `make_movie`: bool  
  If `True`, saves a gameplay video to `results/`

---

## Usage (GVGAI)

First, build the environment:
```bash
bash make_gvgai.sh
```

To parameterize an experiment:
```bash
cd vgdl
```

```python
python -m vgdl.run_EMPA --game_name="demo_bait" --make_movie=True
```

### Parameters
- `game_name`: str  
  Available demo games: `demo_bait`, `demo_aliens`, `demo_butterflies`, `demo_zelda`
- `make_movie`: bool  
  If `True`, saves a visualization of the agent’s internal state to `results/`

---

### Note

Many experiments are computationally intensive:

- GVGAI runs: minutes to ~24 hours  
- Atari runs: ~24–72 hours  

To facilitate evaluation, we include reduced “demo” versions of four GVGAI games:
`demo_aliens`, `demo_bait`, `demo_butterflies`, and `demo_zelda`.

These versions:
- include only two levels per game
- use smaller, simplified game boards

Typical runtimes:
- `demo_aliens`: < 20 minutes  
- others: < 10 minutes  

During execution, the program prints whether the agent is planning or acting, along with episode outcomes.

---

## Results

Representative results and analysis are provided in the paper.

---

## Citing this work

If you use this code or data, please cite:

```bibtex
@article{tsividis2026theorybasedrl,
  author = {Tsividis, P. et al.},
  title = {Human-level learning of complex novel tasks as theory-based modelling, exploration and planning},
  journal = {Philosophical Transactions of the Royal Society A},
  volume = {384},
  pages = {20240529},
  year = {2026},
  doi = {10.1098/rsta.2024.0529}
}
```

---

## Contact

For questions, please contact Pedro Tsividis — p.tsividis [at] gmail [dot] com
