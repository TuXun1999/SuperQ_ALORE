# Lamper XL basket + Performax 18 × 12 dolly (Isaac Lab starter asset)

## Files
- `LamperXL_PerformaxDolly_Articulated.usd`: self-contained ASCII USD. No external meshes/textures.
- `LamperXL_PerformaxDolly_Physics.json`: adjustable nominal physics parameters.
- `build_bucket_dolly_usd.py`: reproducible geometry/physics USD generator **requires original Lamper_XL_IsaacLab_RigidBody.usd**; the delivered USD does not require it.

## Model structure

`/BucketDolly/chassis` is the one main rigid link, with the basket **rigidly attached** to the carpet-covered wooden dolly. The basket visuals and hollow collision mesh from the earlier Lamper XL USD are embedded in the new file.

Four `caster_i` fork links attach to chassis via passive revolute Z-axis joints; four separate `wheel_i` links attach to the corresponding fork with passive revolute Y-axis rolling joints. Total: **9 rigid bodies, 8 passive revolute joints**. The geometry approximates the single-wheel casters shown in the user's photos, following the USD topology of the supplied `movi_nester.usda` reference.

The origin is at the dolly footprint center, with the floor at `z=0` and the wheels starting 1 mm above it. X is the long dolly dimension; Y is the short dimension; Z points upward. USD units = meters.

## Nominal values (estimated; calibrate experimentally)

- Basket: **1.30 kg** (earlier estimate), height **0.5588 m**.
- Dolly: **2.44 kg** estimate; its published footprint is 18 × 12 inches (receipt SKU 2641712).
- Combined assembly: **3.74 kg**; approx. **3.0–4.7 kg** range.
- Fixed chassis (basket + wood + padding): **3.02 kg**.
- Each caster fork **0.10 kg**; each wheel **0.08 kg**.
- Combined COM in USD coordinates: **(-0.0024, 0, 0.2006) m**; approximately **14.1 cm below** the full assembly bounding-box center. Only the chassis COM is stored on chassis, `(0, 0, 0.237) m`; the other masses are independent articulated bodies.
- Wheel radius **0.028 m**, four single wheels (estimated).
- Friction for rubber wheels: static **0.80**, dynamic **0.60** (nominal). Values describe frictional contact traction, *not* the rolling resistance or the floor carpet properties.
- Revolute joint friction: swivel **0.012**, wheel rolling **0.002** (initial tunable PhysX joint parameters; not measurements).

**Note:** The actual friction of basket-on-dolly is not simulated because they are fixed together as one link, consistent with the photographed attached basket.

## Isaac Lab usage

```python
from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils

bucket_dolly_cfg = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/BucketDolly",
    spawn=sim_utils.UsdFileCfg(
        usd_path="/absolute/path/LamperXL_PerformaxDolly_Articulated.usd",
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.005),
        joint_pos={
            "caster_swivel_.*": 0.0,
            "caster_roll_.*": 0.0,
        },
    ),
    actuators={},
)
```

The USD includes its own rigid bodies, joint definitions, collision geometry and masses, so do not spawn it using `RigidObjectCfg`. Disable any external override that would reapply PhysX mass/collision APIs or replace collision approximation. Make sure your ground has a physically reasonable carpet material; combined contact properties depend on the ground material too.

## Calibration checklist

1. Weigh the basket+dolly assembly, and (if practical) the dolly alone. The pictured receipt proves the dolly's size and model, **not its mass**.
2. Measure wheel diameter and approximate caster pivot-to-axle trailing distance; adjust the USD values before training.
3. On the same carpet, gently push the assembly 0.5 m forward, backward and sideways and rotate it ~90°, then compare with a matching simulator test at low speed.
4. Observe whether the four casters swivel freely and whether force is required to reorient them, then adjust `physxJoint:jointFriction` on caster swivel/roll joints.
5. Inspect the initial pose with gravity on, confirm all four wheels contact the floor, and check that the basket/dolly remains fixed as one chassis.

## Validation scope

The ASCII USD was constructed and statically inspected for correct body/joint counts, embedded geometry, and asset-relative references. **It has not been opened or simulated in Isaac Sim/PhysX in this environment.** Treat it as an import-ready *starter asset* rather than a calibrated physical digital twin.
