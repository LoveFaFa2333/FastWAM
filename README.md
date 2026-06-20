# FastWAM（HKCLR 适配版）

基于 [Fast-WAM 官方仓库](https://github.com/yuantianyuan01/FastWAM) 扩展，支持 HKCLR 自采数据训练与 openpi 兼容 WebSocket 推理。

官方文档：[README_upstream_zh.md](./README_upstream_zh.md) · [README_upstream.md](./README_upstream.md)

## 与官方的区别

- 新增 HKCLR 数据/任务配置（双臂 16 维，移动版 19 维）
- 新增 `scripts/serve_policy.py` + `src/fastwam/serving/`（openpi `WebsocketClientPolicy` 协议）
- 其余 LIBERO / RoboTwin 流程不变

## 快速使用

环境安装与 Wan / ActionDiT 准备见官方文档。

**1. 数据** — LeRobot 格式放到 `data/hkclr_dual_arm/`（或 `data/hkclr_wheel_dual_arm/`）

**2. 训练**

```bash
python scripts/precompute_text_embeds.py task=hkclr_uncond_3cam_384_1e-4
bash scripts/train_zero1.sh 8 task=hkclr_uncond_3cam_384_1e-4
# 移动版 task=hkclr_wheel_uncond_3cam_384_1e-4
```

**3. 推理服务**

```bash
python scripts/serve_policy.py \
  --task hkclr_uncond_3cam_384_1e-4 \
  --ckpt <checkpoint.pt> \
  --dataset-stats-path <dataset_stats.json> \
  --port 8000
```

客户端 obs：`{state, images: {cam_high, cam_left_wrist, cam_right_wrist}, prompt}`，与 openpi HKCLR 一致。返回 `actions`（已反归一化 action chunk）。

## 注意

- 不可用官方 RoboTwin 14 维预训练权重
- 首次训练 `pretrained_norm_stats` 保持 `null`
- 真机执行逻辑需自行实现
