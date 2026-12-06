#@title B2 · RGB kontrolünü kırpma öncesine taşı
def patch_rgb_source(source):
    marker = "    train_loader.dataset.transforms = checked_transform\n"
    if marker in source:
        return source

    old_check = '''        rgb_check_start = time.perf_counter()
        rgb_batch = batch["image"][:, 0, :3].detach().permute(0, 2, 3, 1).cpu().numpy()
        if not np.isfinite(rgb_batch).all():
            raise ValueError(f"Eğitim adımı {step}: RGB sonlu sayı içermiyor.")
        for index, rgb in enumerate(np.rint(rgb_batch * 255).astype(np.uint8)):
            check = inspect_rgb(rgb)
            if check["flags"]:
                bad_path = output / f"train_bad_rgb_{step:03d}_{index}.png"
                Image.fromarray(rgb).save(bad_path)
                raise ValueError(f"Eğitimde şüpheli RGB: {check['flags']}. Kare: {bad_path}")
        rgb_check_seconds = time.perf_counter() - rgb_check_start

'''
    new_check = '''    transform = train_loader.dataset.transforms
    rgb_check_seconds = 0.0
    rgb_count = 0

    def checked_transform(image):
        nonlocal rgb_check_seconds, rgb_count
        started = time.perf_counter()
        rgb_count += 1
        raw = image[:3].detach().permute(1, 2, 0).cpu().numpy()
        if not np.isfinite(raw).all():
            raise ValueError(f"Eğitim RGB örneği {rgb_count}: sonlu olmayan piksel.")
        rgb = np.rint(raw * 255).astype(np.uint8)
        check = inspect_rgb(rgb)
        if check["flags"]:
            bad_path = output / f"train_bad_raw_rgb_{rgb_count:06d}.png"
            Image.fromarray(rgb).save(bad_path)
            raise ValueError(f"Eğitimde şüpheli ham RGB: {check['flags']}. Kare: {bad_path}")
        rgb_check_seconds += time.perf_counter() - started
        return transform(image)

    train_loader.dataset.transforms = checked_transform
'''
    changes = (
        (
            "    # Ignore the border and measure channel-wise spatial contrast and horizontal pixel jumps.\n"
            "    center = rgb[12:-12, 12:-12].astype(np.int16)\n"
            "    contrast = int(np.ptp(center, axis=(0, 1)).max())\n",
            "    # Check contrast on the whole image; ignore the border for the noise score.\n"
            "    contrast = int(np.ptp(rgb, axis=(0, 1)).max())\n"
            "    center = rgb[12:-12, 12:-12].astype(np.int16)\n",
        ),
        (
            "    train_loader, val_loader, norm_stats = load_data(args, env)\n"
            "    policy = ACTPolicy(args).cuda().train()\n",
            "    train_loader, val_loader, norm_stats = load_data(args, env)\n"
            + new_check
            + "    policy = ACTPolicy(args).cuda().train()\n",
        ),
        (
            '    for step in range(1, config["train_steps"] + 1):\n'
            "        batch_start = time.perf_counter()\n",
            '    for step in range(1, config["train_steps"] + 1):\n'
            "        rgb_check_seconds = 0.0\n"
            "        batch_start = time.perf_counter()\n",
        ),
        (
            "        batch_seconds = time.perf_counter() - batch_start\n\n" + old_check,
            "        batch_seconds = time.perf_counter() - batch_start - rgb_check_seconds\n\n",
        ),
    )
    for before, after in changes:
        if source.count(before) != 1:
            raise RuntimeError("Pilot betiğinin sürümü beklenen yamayla eşleşmiyor.")
        source = source.replace(before, after, 1)
    return source


if __name__ == "__main__":
    if "worker_path" not in globals() or not worker_path.is_file():
        raise RuntimeError("Bu hücreyi mevcut pilotun açık Colab oturumunda çalıştır.")
    previous = worker_path.read_text(encoding="utf-8")
    updated = patch_rgb_source(previous)
    compile(updated, str(worker_path), "exec")
    if updated != previous:
        worker_path.write_text(updated, encoding="utf-8")
    print("RGB kontrolü hazır. B2-A eğitim hücresini aynı oturumda tekrar çalıştır.")
