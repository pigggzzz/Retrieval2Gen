此处仅定义合成测试场景。pytest 在 tmp_path/synthetic 下创建两条独立查询及固定阶段输出，用于验证统计和离线重建。任何测试都不写入 runs/pilot 或 runs/main。
