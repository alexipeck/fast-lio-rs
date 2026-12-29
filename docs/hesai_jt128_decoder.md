# Hesai JT128 decoder spec

What a Rust decoder needs in order to turn raw JT128 UDP packets into FAST-LIO inputs: one point frame where every point has a time offset, plus a stream of IMU samples.

**Sources read**
- `HesaiTechnology/HesaiLidar_SDK_2.0` @ `357ff14` (2026-10-27)
- `HesaiTechnology/HesaiLidar_ROS_2.0` @ `3d54078` (2026-10-27)

In the SDK, the JT128 path is the v1.4 parser with type `STR_OTHER`. Paths below are relative to the SDK root. References to `src/…` point into [hku-mars/FAST_LIO](https://github.com/hku-mars/FAST_LIO) at commit `7cc4175`.

**Confidence tags**
- **[SDK]**: read directly from code.
- **[inferred]**: deduced from code, not stated anywhere.
- **[verify]**: needs a packet capture to settle.

---

## 1. Transport

- **Point data** [SDK]: Sensor → host over UDP, one point packet per datagram. The SDK's default destination port is 2368 (`libhesai/driver_param.h`).
- **Fault messages** [SDK]: These share the stream and start with `CD DC`. Ignore them.
- **Control and calibration** [SDK]: PTC over TCP, port 9347. Command `0x05` returns the angle calibration and `0xA9` returns the firetimes (`libhesai/PtcClient/include/ptc_client.h`). This spec does not cover PTC framing.

## 2. Recognising a JT128 packet [SDK]

| Byte | Value |
|---|---|
| 0–1 | `EE FF` (delimiter) |
| 2 | `1` (protocol major) |
| 3 | `4` (protocol minor) |
| 4 | status-info version **≥ 137 → JT128** (128–136 = OT128, < 128 = Pandar128) |

Reject the datagram if its length differs from the size computed in §3. The SDK does the same (`libhesai/UdpParser/udp_parser.h`).

## 3. Packet layout [SDK]

The packet is packed with no padding and is little-endian throughout, except one UTC form in §4.1. Sources: `libhesai/UdpProtocol/udp_protocol_v1_4.h` and `udp_protocol_header.h`.

### Pre-header and header (12 bytes)

| Off | Size | Field |
|---|---|---|
| 0 | 2 | delimiter `0xFFEE` |
| 2 | 1 | version major |
| 3 | 1 | version minor |
| 4 | 1 | status-info version |
| 5 | 1 | reserved |
| 6 | 1 | `L` = laser (channel) count |
| 7 | 1 | `B` = block count |
| 8 | 1 | echo count (return type of the first block) |
| 9 | 1 | distance unit, in **mm** (metres = value / 1000) |
| 10 | 1 | echo num |
| 11 | 1 | status flags (below) |

**Status flags (byte 11)**

| Bit | Meaning | Effect on layout |
|---|---|---|
| `0x01` | sequence number present | +4 bytes in trailer |
| `0x02` | IMU present | +22 bytes in trailer |
| `0x04` | function safety present | +17 bytes in trailer |
| `0x08` | signature present | +32 bytes at end |
| `0x10` | SDK: confidence byte per point. JT128 manual: reserved | +1 byte per channel unit |
| `0x20` | JT128 manual: confidence byte per point. SDK: weight factor | +1 byte per channel unit |
| `0x40` | env-light byte per point | +1 byte per channel unit |

Read `L`, `B` and the flags from every packet. Don't hard-code them. The SDK sizes its buffers for at most 400 points per packet and 4000 packets per frame.

### Body (starts at offset 12)

`B` blocks. Each block is a `u16` azimuth in units of 0.01°, followed by `L` channel units in channel order.

**Channel unit**

| Bytes | Field |
|---|---|
| 2 | `u16` distance (× distance unit; 0 = no return) |
| 1 | `u8` reflectivity |
| 0–3 | optional, in this order: the SDK's confidence (`0x10`), the JT128's confidence byte (`0x20`, the SDK's weight factor), env light (`0x40`) |

`unit_size = 3 + popcount(flags & 0x70)`.

On JT128 the `0x20` byte is the manual's **confidence byte** (J01-en-250920 §3.1). It packs two fields: bits 7–6 are the cover lens's **contamination level** (0–3) and bits 5–0 the **discrete-noise level** (0–63), higher for a return more likely to be noise (rain, fog, dust, exhaust). The decoder carries it as `Point::confidence`, with `noise_level()` and `dirt_level()`, 0 when the flag is clear; it filters nothing.

### Trailer, in order

| Size | Section | Present when |
|---|---|---|
| 4 | `u32` body CRC | always |
| 17 | function safety | `0x04` |
| 26 | tail (below) | always |
| 4 | `u32` sequence number | `0x01` |
| 22 | IMU (§7) | `0x02` |
| 4 | `u32` tail CRC | always |
| 32 | signature | `0x08` |

```
packet_size = 12 + B*(2 + L*unit_size) + 4 + [17] + 26 + [4] + [22] + 4 + [32]
```

### Tail (26 bytes)

| Off | Size | Field |
|---|---|---|
| +0 | 3 | reserved status 1 (`u16` data, `u8` id) |
| +3 | 3 | reserved status 2 |
| +6 | 3 | reserved status 3 |
| +9 | 2 | azimuth flag: 2 bits per block, block `b` at bit `2*(7-b)`. JT128 does not use it |
| +11 | 1 | operational mode |
| +12 | 1 | return mode (below) |
| +13 | 2 | motor speed. **JT128: units of 0.1 RPM**. The SDK scales by 0.1 for JT128 only |
| +15 | 6 | UTC (§4.1) |
| +21 | 4 | `u32` µs within the current second |
| +25 | 1 | factory info |

**Return mode (tail +12)**

| Code | Mode |
|---|---|
| `0x33` | first |
| `0x34` | second |
| `0x35` | third |
| `0x36` | fourth |
| `0x37` | strongest |
| `0x38` | last |
| `0x39` | two returns: the first block the last, the second the strongest |
| `0x3B` | two returns: the first block the last, the second the first |
| `0x3C` | two returns: the first block the first, the second the strongest |
| `0x3D` | triple |

Codes `0x39` and above mean multi-return.

**Two returns a shot.** Both blocks of a packet hold the same firing, at the same block azimuth, and the head moves on by one step from packet to packet.
- A shot with one return is sent as two equal blocks, or with one block empty. How many shots have two different returns depends on the scene, since edges give them. Of the shots that came back: 0.007 % in three 5 s captures of a room, 0.45 % over a 7 minute walk round a cylinder indoors (0.36 % in its middle half second, 2.2 % in its busiest).
- When the first block's return is itself the strongest, the second block holds the second strongest. The packet does not say so.
- The decoder gives a shot's one return once, and two different returns as two points with the scanner's name for each and their order along the beam (`Point::echo`, `echo.rs`).

## 4. Time

### 4.1 Packet time [SDK]

`t_pkt_us = utc_seconds * 1_000_000 + tail_us`

The UTC field has two encodings:

- **Calendar form** (`utc[0] != 0`): the six bytes are year − 1900, month (1–12), day, hour, minute, second, all in UTC. If the year byte is below 70, the SDK returns time 0; treat that as "no time".
  - The SDK converts this with `mktime`, subtracts the local timezone, adds a day and then subtracts 86 400 s. The net result is plain `timegm`. In Rust, compute the epoch directly and never touch the local timezone.
- **Epoch form** (`utc[0] == 0`): bytes 2–5 are a **big-endian** `u32` of Unix seconds.

The SDK can stamp packets with host receive time instead (`use_timestamp_type != 0`). Don't do that here. The IMU and the points share the sensor clock, and FAST-LIO only needs that clock to be consistent.

### 4.2 Per-point time [SDK]

```
t_point_ns = t_pkt_us*1000 + block_offset_ns(b) + firetime_ns[ch]
block_offset_ns(b) = -1_888_000 - 111_000 * floor((B - 1 - b) / k)    // k = 2 if return mode >= 0x39, else 1
```

Source: `udp1_4_parser.h`, `ComputeXYZI`, constants `OTHER_BLOCK_NS_OFFSET{1,2}`.

- The last block fired 1.888 ms before the packet timestamp. Each earlier block steps back a further 111 µs, which matches one 0.4° azimuth step at 10 Hz (900 steps in 100 ms).
- The SDK applies both terms **only when a firetimes file is loaded**. Without one, every point gets the packet time, and that shifts the whole cloud about 1.9 ms relative to the IMU. Keep the block term even without the file.
- **Measured at 10 Hz** (`room-2.pcap`): one packet every 222.92 µs, so 111.46 µs per block, against the SDK's 111 µs.
- **The decoder derives the spacing; the SDK hard-codes 111 µs whatever the motor speed.** The spacing in use is a running mean (about 64 packets) of the time between packets that follow each other, divided by the firings a packet, starting from 111 µs. `DecoderConfig::sdk_block_spacing` restores the SDK's constant, for the comparison with its output. `lio` prints the measured value. The 1.888 ms from the last block to the packet's timestamp is still the SDK's constant: nothing in the packets gives it. A synthetic 1,200 RPM stream (0.8° a block) is cut into 450-block frames 50 ms apart (`twenty_hertz_frames_are_one_turn`).

### 4.3 What FAST-LIO expects

- `t0` = earliest `t_point` in the frame. This becomes `lidar_beg_time`.
- Each point carries `dt_ms = (t_point - t0) / 1e6`. It goes into PCL's `curvature` field (`src/preprocess.cpp:418`), and FAST-LIO sorts by it.

## 5. Geometry [SDK]

```
d   = raw_dist * dist_unit_mm / 1000                               // m, from the optical centre; drop raw_dist == 0
az  = raw_az/100 + az_corr[ch] + s * firetime_ns[ch] * (motor_raw*0.1) * 6e-9   // deg
el  = el_corr[ch]                                                   // deg
x = d*cos(el)*sin(az);  y = d*cos(el)*cos(az);  z = d*sin(el)
```

**The firetime azimuth term**
- `s` is +1 when azimuth increases packet to packet and −1 otherwise.
- The SDK applies the term only when `firetimes_flag` is set. Its driver sets the flag on by default.
- The term is the extra rotation during the channel's firing delay. RPM × 6 = deg/s.

**Axes.** Azimuth 0 points along **+Y** and 90° along **+X**, with Z up. That is Hesai's Y-forward, X-right convention, not ROS REP-103's X-forward, Y-left. To convert: `(x_ros, y_ros, z) = (y, −x, z)`. Either do this once in the decoder or fold it into FAST-LIO's extrinsic.

On the housing (JT128 user manual, §1.3): azimuth 0, and so +Y, points toward the side with the connector. Azimuth increases clockwise seen from above, the way the head spins, so +X is 90° clockwise from the connector. Z is the dome's axis. This holds only with the unit's own angle file. The offsets in that file include the unit's encoder zero, so another unit's file turns the whole cloud: Hesai's sample file turns it about 170° on the first unit.

**Optical-centre correction** (`distance_correction_flag`, off by default in the SDK; on by default here, `DecoderConfig::optical_centre`, `lio --optical-centre`)
- The SDK applies it only when `d > 0.09 m`.
- Computes `p = d*u(az_corr, el_corr) + c` from the channel's own angles, with `c = (−0.0076, 0.01367, 0.01274)` m: the optical centre with the head at azimuth 0 (JT128 manual, Figure 5). It then takes `d = |p|` and truncates the angles of `p` to 1/25600° (`GeneralParser::GetDistanceCorrection`). The head's azimuth is added after, so the centre turns with the head. Each point moves by |c| = 2.0 cm.
- The JT128 constructor sets `c` in `udp1_4_parser.h`.
- Off, a point is measured from the optical centre, which circles the axis 15.6 mm out and 12.74 mm above the origin. On, it is measured from the origin of the manual's frame (§1.3–1.4), on the axis 47.84 mm above the base.
- **Two lengths go by "range".** The scanner's reading, `d` above, counts along the beam from the optical centre. `|p|`, which `Point::range`, the rays and everything after them carry, counts from the axis origin and is 12.6 to 19.7 mm longer, by laser, at every distance. Say which one a figure is.
- The SDK takes those angles with `atan2f` and `asinf`, whose last bit belongs to the C library. Between glibc 2.35 and macOS, about 1% of the truncated angles land a step (1/25600°) apart. The decoder takes them in double and rounds to float, which is correctly rounded on every platform and matches the SDK on glibc 2.43 bit for bit (`fixtures/README.md`).
- Decoding costs 26.6 ns a point with it on, against 9.3 off (Apple M4, `room-2.pcap`): 2.9% of one core at the JT128's point rate.

**Notes**
- The SDK rounds angles to 1/25600° and looks up sin/cos in two 9.2 M-entry float tables, about 74 MB in total. Compute sin/cos directly in Rust.
- Elevation spans about −4.4° to 90.5°; the SDK's remake config uses this range.
- Per-channel azimuth offsets are large, and they include the unit's encoder zero, so they differ from unit to unit. Hesai's sample file has 161°–270°; the first unit has −54° to +45°, plus −289° for channel 128, which points almost straight up. The channels in one block do not point in one direction.

## 6. Frame splitting [SDK]

**What the SDK does**
- Watches the first-block azimuth of each packet.
- Works out the rotation direction from the last three values.
- Starts a new frame when the azimuth crosses `frame_start_azimuth`, default 0°.
- The packet that triggers the split belongs to the *next* frame. Source: `general_parser.h`, `IsNeedFrameSplit`.

**For Rust:** cut when the first-block azimuth wraps past the start angle in the rotation direction. Use the sequence number (when `0x01` is set) to count dropped packets.

## 7. IMU

It sits in the trailer when status `0x02` is set: 22 bytes, right after the tail and the optional sequence number. Hesai's docs say the IMU data starts at the 31st byte. That matches counting from the start of the tail: 26 + 4 + 1.

| Off | Type | Field | Scale [SDK] |
|---|---|---|---|
| +0 | i16 | temperature | ÷100 → °C |
| +2 | u16 | accel scale | — |
| +4 | u16 | gyro scale | — |
| +6 | u32 | IMU timestamp counter | SDK multiplies by 25, then never uses it. **Always 0** on the unit captured |
| +10 | i16 ×3 | accel x, y, z | `raw * accel_scale / 1e6` |
| +16 | i16 ×3 | gyro x, y, z | `raw * gyro_scale / 1e5` |

### Units [confirmed on `room-2.pcap`]

The SDK never names units. Two pieces of evidence:

- The ROS driver copies the raw values straight into `sensor_msgs/Imu`, next to commented-out helpers named `From_g_To_ms2` and `From_degs_To_rads` (`src/manager/source_driver_ros2.hpp:422-430`).
- On the captured unit the scale fields read 122 and 3049. That is 1.22e-4 g and 0.03049 °/s per LSB, matching a 16-bit IMU set to ±4 g and ±1000 °/s.

So the values are **accel in g** and **gyro in deg/s**. The Hesai ROS driver therefore breaks REP-145.

The capture confirms this:
- Over the first 6.8 s, which are stationary, |accel| is 0.993.
- Gyro noise is 0.1–0.5 per axis. That is plausible in °/s and impossible in rad/s.
- The handheld peak is 167, inside the ±1000 °/s range.

**For FAST-LIO:**
- **Gyro must be converted to rad/s.** Otherwise rotation comes out 57× too large.
- Accel in g is fine as it is. FAST-LIO rescales by the startup mean (`src/IMU_Processing.hpp:266`).

### Timing [SDK]

The SDK stamps each IMU sample with the time of the packet that carries it. Its driver emits a sample only when the six values differ from the previous one (`driver/hesai_lidar_sdk.hpp:270-274`). That causes two problems:

1. **Timing jitter.** The timestamp is off by however long the sample sat before a packet carried it.
2. **Lost samples.** Real consecutive samples with identical values get dropped. That happens most while the sensor is stationary, which is exactly when FAST-LIO estimates gravity and gyro bias.

**The counter can't help on this unit:** it was 0 in all 466,361 packets. Measured instead:
- **Rate:** the six values change every 4.91 ms (median), so the IMU runs at 200 Hz. Each sample repeats in 22 or 23 consecutive packets.
- **Jitter:** the 1st–99th percentile interval between changes is 4.89–5.15 ms. That spread is the timing error from stamping by packet.
- **Merged samples:** 11 of 20,784 changes came after about twice the nominal gap (44–45 packets, ~10 ms). Those are identical consecutive samples, which the SDK's value comparison merges into one.

**For Rust:**
- Detect samples by a change in any of the six raw values.
- Stamp each sample with the packet time of the first packet that carries it.
- Split a run of identical values lasting about k × the nominal 22.4 packets into k samples spaced 5 ms apart. That recovers what the SDK drops.

### Axes [partly measured]

At rest the accelerometer reads (+0.024, −0.004, +0.992) g, so the IMU's +z points up, like the LiDAR's. Whether the IMU's x and y match the LiDAR's x and y is still open.

Nothing in the SDK relates the IMU's axes to the LiDAR's. The LiDAR transform parameter only moves points. Get the relationship from the JT128 manual, or measure it: compare gravity's direction at rest with the ground-plane normal. The result goes into FAST-LIO's `extrinsic_R` / `extrinsic_T`.

## 8. Calibration files [SDK]

The two files come from different places:

- **Angle correction is per-unit factory calibration, stored on the sensor.**
  - When connected live, the SDK downloads it over PTC (`lidar.h` `LoadCorrectionForUdpParser`). It has a `SaveCorrectionFile` helper that writes it to disk.
  - In PCAP mode, the SDK needs it as a file.
  - Fetch it once, while the sensor is awake under its own management, and keep it with the unit. Hesai's PandarView 2 can also export it.
- **Firetimes are model-level for the JT128.** The SDK fetches firetimes over PTC only for ATX and QT128. For the JT128 it always loads a file. Use the SDK's `correction/firetime_correction/JT128_Firetime Correction File.csv`, or Hesai's download for the model.

**PTC request** (version 1, plain TCP, port 9347; `PtcParser/include/ptc_1_0_parser.h`):
- Send 8 bytes: `47 74 <cmd> 00 00 00 00 00`. That is identifier `0x47 0x74`, the command, a return code of 0, and a big-endian u32 payload length of 0.
- The reply starts with the same 8-byte header, carrying the return code (0 means success) and the payload length, followed by the payload.
- Command `0x05` returns the angle-correction CSV text described below, as the SDK passes it straight to its CSV parser.

**Angle correction (CSV)**
- Header `Channel,Elevation,Azimuth`. There is also a variant whose first line is `EEFF`, followed by one more line to skip.
- Then 128 rows of `id,elevation_deg,azimuth_deg`.
- The last line is a 64-hex SHA-256 of the preceding text. The SDK only warns when it doesn't match; `lio` warns too.
- **As the sensor sends it** (PTC `0x05`, read from the first unit): a 4,096-byte flash page. The CSV with `\n` line ends and its hash line, then `0xFF` padding, then 4 binary bytes. Save the payload as is. The SDK and the `jt128` crate both skip the padding, which forms one more line that is neither a row nor a hash.

**Firetimes (CSV)**
- May start with a UTF-8 BOM.
- Header `channel,firetime/us`.
- Rows of `id,µs` (float). The SDK multiplies by 1000 and truncates to integer ns.

## 9. Left to the Rust decoder

- **CRCs.** Neither CRC field is ever checked by the SDK, and the polynomial is unconfirmed. **[verify]**
- **Multi-return.** FAST-LIO expects one return per beam. `lio::Estimator` gives it one return of each shot (`set_path_return`, `lio --path-return`), by default the one the mode names first, whose name always holds. The rays keep both.
- **Noise filtering.** Optionally drop points using the dirty and noise levels (§3).

## 10. Checklist for the first capture

1. Header values: `L`, `B`, distance unit and status flags.
2. Packets per second, and packets per frame at 10 Hz.
3. At rest: |accel| ≈ 1.0 (in g) and gyro ≈ 0. Then rotate the sensor 90° about Z by hand: the integrated gyro should read about 90, which confirms deg/s.
4. The IMU counter tick, from a counter-vs-`t_pkt` fit, and how many packets repeat each sample. Together these give the IMU rate.
5. Whether +Y points to the sensor's marked front.
6. The 20 Hz block spacing (§4.2).

Items 1–4 are answered in §11 from `room-2.pcap`, and so are the IMU's axes: they are the LiDAR's.
- Item 5: answered by the manual. +Y points toward the connector (§5, "Axes").
- Item 6 needs a 20 Hz capture. 20 Hz is not planned for now (2026-10-29).

The decoder reproduces Hesai SDK 2.0's points bit for bit, with its optical-centre correction off and on, and all of its IMU samples (`fixtures/README.md`, "Hesai SDK reference").

## 11. Measured on `room-2.pcap`

A 104 s indoor capture. The first 6.8 s are stationary; the rest is handheld.

| Item | Value |
|---|---|
| Packets | 466,361 UDP datagrams of 1100 bytes, sensor 192.168.50.201:2368 to host :2368, none other |
| Header | v1.4, status-info version 137 (JT128), `L` = 128, `B` = 2, distance unit 4 mm, echo count 0, echo num 1 |
| Flags | `0x23`: sequence number, IMU, confidence byte. So the channel unit is 4 bytes |
| Return / mode | `0x37` strongest (single return); operational mode 0 |
| Motor speed | 5985–5993 raw, i.e. 598.5–599.3 RPM at 0.1 RPM per unit |
| Sequence | 0 gaps, 0 lost |
| Frames | 450 packets and 115,200 point slots per frame, one every 100.32 ms (9.97 Hz); 1038 frames |
| Block step | 0.40° (0.39° twice, encoder jitter) |
| Points | 4.0% no return. Range median 1.81 m, 5th percentile 0.64 m, minimum 0.096 m (the sensor's own surroundings), maximum 62.8 m |
| Clock | Calendar-form UTC. Sensor time runs 0.367 s behind the capture host, so the sensor is not synced to the host |
| IMU temperature | 34.9 °C rising to 37.2 °C over 104 s |
| After the wake | For 0.227 s after the last spin-up packet, channels 116–127 (near vertical) read 3.72–3.75 m to a ceiling 1.69 m away, reflectivity is 60–90 against 15–35 after, and frames carry about 30% more points. The change comes within one packet. Only the point bytes differ: no header, tail or status field marks it. The same 0.227 s on two later wakes of the unit (2026-10-29 and 2026-10-30); captures that start with the sensor already running have neither the spin-up nor this |

**Found when running FAST-LIO on the capture:**
- **IMU-to-LiDAR rotation: none.** With the unit's own angle file, the IMU's axes are the LiDAR's, so FAST-LIO's identity `extrinsic_R` applies.
  - FAST-LIO's online extrinsic estimation, started at 0°, −10° and +10° of yaw, settles within 0.8° of the identity each time. The rotations of 90°, 180° and 270° about z run thousands of metres away.
  - With Hesai's sample angle file, the same data needed 180° about z instead. That file's azimuths are about 170.5° higher than the unit's, which turns the cloud; the 180° made up for it. Among the eight axis-aligned candidates that keep z up or down, only 180° gave a bounded path then.
  - The translation stays 0. The online estimate puts the LiDAR origin about 2 cm above the IMU. A handheld room capture doesn't pin a translation down well, so this is not applied.
- **The operator is in view.** From about 0.3 s in, about 25% of beams return nothing and a further quarter of the returns fall within 0.5 m. Those points move with the sensor, so `blind` must be about 1 m for handheld use.

**Decoder rules that follow:**
- **Spin-up packets.** Drop packets across which the head doesn't advance by about 0.4° a firing. The first 66 packets after wake (~15 ms) report azimuth 0 for both blocks while the motor spins up. With one return a shot the packet's two blocks show the step. With two returns both blocks are one firing and always equal, so the step is taken from the packet before: a stream's very first packet is held until the next one shows the head turning.
- **After the wake.** Drop the points of the 0.5 s of packet time after the last spin-up packet, about twice the 0.227 s measured (`DecoderConfig::wake_hold`, `lio --wake-hold`); the IMU samples are kept. A spin-up also ends the frame in progress and starts frame splitting over, so a wake in the middle of a stream does not join frames across the standby. Without this, FAST-LIO's first map holds a ceiling 2 m too high: on `room-2.pcap`, 108,901 points more than 2.3 m above the sensor in the first 5.8 s, against 2 with it.
- **IMU.** De-duplicate and stamp as described in §7.
- **Blind distance.** Set it to about 0.5 m, so returns from the mount and the operator are dropped.

## Interface to the algorithm crate

```rust
pub struct ImuSample { pub t: f64, pub acc: [f64; 3], pub gyro: [f64; 3] }    // s, g or m/s², rad/s
pub struct Point     { pub x: f32, pub y: f32, pub z: f32, pub intensity: f32, pub dt_ms: f32,
                       pub range: f32, pub confidence: u8 }                 // m; confidence byte, 0 if none
pub struct Frame     { pub t0: f64, pub points: Vec<Point> }                    // t0 in s, sensor clock
```
