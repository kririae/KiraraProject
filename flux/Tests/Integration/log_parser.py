"""Parse the statistics that a FLux log reports."""

import re

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_PREFIX = re.compile(
    r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+\] \[[^\]]+\] \[[A-Z]\] (?:\[[^\]\s]+:\d+\] )?"
)
_DEVICE = re.compile(r"OptixDeviceSession: using CUDA device \d+ \('(.*)'\)$")
_RESIDENT_THREADS = re.compile(r"OptixDeviceSession: estimated resident threads (\d+)$")
_ADAPTIVE = re.compile(r"adaptive sampling noise threshold (\S+), min samples (\d+)$")
_STACK_SIZES = re.compile(r"OptiX stack sizes \(bytes\): (.*)$")
_FUNCTION_PROPERTIES = re.compile(r"OptiX \[COMPILER\]: Function properties for (\S+)$")
_ENTRY_PROPERTIES = re.compile(r'Info: Properties for entry function "([^"]+)"$')
_SHADER_ROW = re.compile(r"^(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)$")

_RENDER_FIELDS = {
    "camera paths": ("camera_paths", int),
    "render time (ms)": ("elapsed_ms", float),
    "throughput (Mpaths/s)": ("mpaths_per_second", float),
}
_COMPILE_FIELDS = {
    "new shader(s)": ("new_shaders", int),
    "live shader(s)": ("live_shaders", int),
    "wall time (ms)": ("wall_ms", float),
    "Slang, summed (ms)": ("slang_ms", float),
    "NVRTC, summed (ms)": ("nvrtc_ms", float),
    "shader module, summed (ms)": ("shader_module_ms", float),
    "raygen module (ms)": ("megakernel_module_ms", float),
    "link (ms)": ("link_ms", float),
}
_FUNCTION_FIELDS = {
    "register count": ("register_count", int),
    "direct stack size (bytes)": ("direct_stack_bytes", int),
    "direct spills (bytes)": ("direct_spills_bytes", int),
    "continuation stack size (bytes)": ("continuation_stack_bytes", int),
    "continuation spills (bytes)": ("continuation_spills_bytes", int),
}
_ENTRY_FIELDS = {
    "basic block(s)": ("basic_blocks", int),
    "instruction(s)": ("instructions", int),
}
_STACK_SIZE_KEYS = (
    "raygen", "miss", "closest_hit", "any_hit", "intersection",
    "continuation_callable", "direct_callable",
)


def _to_blocks(text: str) -> list[tuple[str, list[str]]]:
    """Splits a log into headers, each with the tab-indented lines that follow it.

    A header is a line without its logger prefix, or an unprefixed line that a multi-line
    message continues with, such as `Info: Module Statistics`.
    """
    blocks = []
    for line in text.splitlines():
        line = _PREFIX.sub("", _ANSI.sub("", line), count=1)
        if line.startswith("\t"):
            if blocks:
                blocks[-1][1].append(line[1:])
        else:
            blocks.append((line.rstrip(), []))
    return blocks


def _read_fields(lines: list[str], schema: dict) -> dict | None:
    """Returns the fields of `schema` that `name : value` lines give, or None if one is missing or malformed."""
    values = {}
    for line in lines:
        name, colon, value = line.partition(":")
        if colon and name.strip() in schema:
            key, convert = schema[name.strip()]
            try:
                values[key] = convert(value.strip())
            except ValueError:
                return None
    if len(values) != len(schema):
        return None
    return values


def _read_shader_rows(lines: list[str]) -> list[dict]:
    shaders = []
    for line in lines:
        match = _SHADER_ROW.match(line.strip())
        if match:
            shaders.append({
                "name": match[1],
                "slang_ms": float(match[2]),
                "nvrtc_ms": float(match[3]),
                "module_ms": float(match[4]),
                "bsdf_direct_stack_bytes": int(match[5]),
                "edf_direct_stack_bytes": int(match[6]),
            })
    return shaders


def _is_entry(name: str, entry: str) -> bool:
    """Tells whether an OptiX function name, which may carry a mangled suffix, names `entry`."""
    return name == entry or name.startswith(entry + "__")


def parse_flux_log(text: str, *, expect_cold_optix: bool = False) -> dict:
    """Returns the device, cache, compiler, and render statistics of one FLux run.

    A statistic that the log does not report is None, and never 0. Where the log reports
    a statistic more than once, the last report wins. With `expect_cold_optix`, `warnings`
    names each sign that the OptiX compiler did not run cold.
    """
    # The binary of an anchor may still print the names that these had before.
    text = text.replace("__raygen__megakernel", "__raygen__path")
    text = text.replace("megakernel module (ms)", "raygen module (ms)")
    result = {
        "device_name": None,
        "estimated_resident_threads": None,
        "disk_cache_hit": False,
        "adaptive": None,
        "render_stats": None,
        "render_stats_trials": [],
        "compile_stats": None,
        "stack_sizes": None,
        "raygen_properties": None,
        "callable_properties": {"bsdf": [], "edf": [], "max_shader_direct_stack_bytes": None},
        "warnings": [],
    }
    callables = result["callable_properties"]
    shaders = []
    raygen_entry = {"basic_blocks": None, "instructions": None}

    for header, lines in _to_blocks(text):
        if match := _DEVICE.search(header):
            result["device_name"] = match[1]
        elif match := _RESIDENT_THREADS.search(header):
            result["estimated_resident_threads"] = int(match[1])
        elif header.startswith("OptiX [DISKCACHE]: Cache hit"):
            result["disk_cache_hit"] = True
        elif match := _ADAPTIVE.search(header):
            try:
                result["adaptive"] = {
                    "noise_threshold": float(match[1]),
                    "min_samples": int(match[2]),
                }
            except ValueError:
                pass
        elif header == "render statistics":
            parsed_render = _read_fields(lines, _RENDER_FIELDS)
            result["render_stats"] = parsed_render
            if parsed_render is not None:
                result["render_stats_trials"].append(parsed_render)
        elif header == "OptixContext: compile statistics":
            result["compile_stats"] = _read_fields(lines, _COMPILE_FIELDS)
        elif header == "OptixContext: statistics for each new shader":
            shaders += _read_shader_rows(lines)
        elif match := _STACK_SIZES.search(header):
            sizes = {
                key.replace("-", "_"): int(value)
                for key, value in re.findall(r"([\w-]+)=(\d+)", match[1])
            }
            if all(key in sizes for key in _STACK_SIZE_KEYS):
                result["stack_sizes"] = {key: sizes[key] for key in _STACK_SIZE_KEYS}
        elif match := _FUNCTION_PROPERTIES.search(header):
            properties = _read_fields(lines, _FUNCTION_FIELDS)
            if properties is None:
                continue
            if _is_entry(match[1], "__raygen__path"):
                result["raygen_properties"] = properties
            elif _is_entry(match[1], "__direct_callable__bsdf"):
                callables["bsdf"].append(properties)
            elif _is_entry(match[1], "__direct_callable__edf"):
                callables["edf"].append(properties)
        elif (match := _ENTRY_PROPERTIES.search(header)) and _is_entry(
            match[1], "__raygen__path"
        ):
            raygen_entry = _read_fields(lines, _ENTRY_FIELDS) or raygen_entry

    if result["raygen_properties"] is not None:
        result["raygen_properties"].update(raygen_entry)
    if result["compile_stats"] is not None:
        result["compile_stats"]["shaders"] = shaders

    direct_stacks = [
        size
        for shader in shaders
        for size in (shader["bsdf_direct_stack_bytes"], shader["edf_direct_stack_bytes"])
    ]
    direct_stacks += [p["direct_stack_bytes"] for p in callables["bsdf"] + callables["edf"]]
    if direct_stacks:
        callables["max_shader_direct_stack_bytes"] = max(direct_stacks)
    elif (
        (result["compile_stats"] is not None and result["compile_stats"].get("live_shaders") == 0)
        or (result["stack_sizes"] is not None and result["stack_sizes"].get("direct_callable") == 0)
    ):
        callables["max_shader_direct_stack_bytes"] = 0

    if expect_cold_optix:
        if result["disk_cache_hit"]:
            result["warnings"].append("optix_disk_cache_hit")
        if result["raygen_properties"] is None:
            result["warnings"].append("missing_raygen_compiler_properties")
        if result["render_stats"] is None:
            result["warnings"].append("missing_render_stats")
    return result
