#!/usr/bin/env node
/**
 * Idempotent post-`cap add android` configuration for MuJoCo RL 3D Studio.
 *
 * - strings.xml        -> app name "MuJoCo RL 3D"
 * - styles.xml/colors  -> dark #060913 status bar and navigation bar
 * - AndroidManifest    -> no cleartext traffic, resizeable activity, no backups, INTERNET-only permissions
 * - launcher icons     -> raster PNG + adaptive icon XMLs generated from public/icon-512.png
 *
 * Safe to run repeatedly: every step rewrites to the same final state.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const MAIN = join(ROOT, 'android', 'app', 'src', 'main');
const RES = join(MAIN, 'res');

const APP_NAME = 'MuJoCo RL 3D';
const APP_ID = 'dev.xayn0.mujocorl3d';
const BG = '#060913';
const ALLOWED_PERMISSIONS = new Set(['android.permission.INTERNET']);

const ICON_SOURCE = 'public/icon-512.png';
const MIPMAP_DENSITIES = ['mdpi', 'hdpi', 'xhdpi', 'xxhdpi', 'xxxhdpi'];
const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47]);

const log = (msg) => console.log(`[configure-android] ${msg}`);

/** Writes a file only when its content changes; returns true when written. */
function writeIfChanged(file, content) {
  mkdirSync(dirname(file), { recursive: true });
  if (existsSync(file)) {
    const next = Buffer.isBuffer(content) ? content : Buffer.from(content, 'utf8');
    if (readFileSync(file).equals(next)) return false;
  }
  writeFileSync(file, content);
  return true;
}

function report(file, changed) {
  log(`${changed ? 'updated  ' : 'unchanged'} ${file.slice(ROOT.length + 1).replaceAll('\\', '/')}`);
}

function configureStrings() {
  const file = join(RES, 'values', 'strings.xml');
  const previous = existsSync(file) ? readFileSync(file, 'utf8') : '';
  const read = (name, fallback) =>
    previous.match(new RegExp(`<string name="${name}">([^<]*)</string>`))?.[1] ?? fallback;
  const xml = `<?xml version='1.0' encoding='utf-8'?>
<resources>
    <string name="app_name">${APP_NAME}</string>
    <string name="title_activity_main">${APP_NAME}</string>
    <string name="package_name">${read('package_name', APP_ID)}</string>
    <string name="custom_url_scheme">${read('custom_url_scheme', APP_ID)}</string>
</resources>
`;
  report(file, writeIfChanged(file, xml));
}

function configureTheme() {
  const colors = `<?xml version="1.0" encoding="utf-8"?>
<resources>
    <color name="mujoco_bg">${BG}</color>
    <color name="colorPrimary">${BG}</color>
    <color name="colorPrimaryDark">${BG}</color>
    <color name="colorAccent">#22D3EE</color>
</resources>
`;
  const colorsFile = join(RES, 'values', 'mujoco_colors.xml');
  report(colorsFile, writeIfChanged(colorsFile, colors));

  // The Capacitor template already defines ic_launcher_background in this file; overwrite it in place.
  const launcherBg = `<?xml version="1.0" encoding="utf-8"?>
<resources>
    <color name="ic_launcher_background">${BG}</color>
</resources>
`;
  const launcherBgFile = join(RES, 'values', 'ic_launcher_background.xml');
  report(launcherBgFile, writeIfChanged(launcherBgFile, launcherBg));

  // AppTheme.NoActionBar intentionally sets no android:background (it would repaint the WebView host).
  const styles = `<?xml version="1.0" encoding="utf-8"?>
<resources>

    <!-- Base application theme: dark chrome matching the MuJoCo RL 3D Studio UI. -->
    <style name="AppTheme" parent="Theme.AppCompat.DayNight.NoActionBar">
        <item name="colorPrimary">@color/colorPrimary</item>
        <item name="colorPrimaryDark">@color/colorPrimaryDark</item>
        <item name="colorAccent">@color/colorAccent</item>
        <item name="android:statusBarColor">@color/mujoco_bg</item>
        <item name="android:navigationBarColor">@color/mujoco_bg</item>
        <item name="android:windowBackground">@color/mujoco_bg</item>
        <item name="android:windowLightStatusBar">false</item>
    </style>

    <style name="AppTheme.NoActionBar" parent="Theme.AppCompat.DayNight.NoActionBar">
        <item name="windowActionBar">false</item>
        <item name="windowNoTitle">true</item>
        <item name="colorPrimary">@color/colorPrimary</item>
        <item name="colorPrimaryDark">@color/colorPrimaryDark</item>
        <item name="colorAccent">@color/colorAccent</item>
        <item name="android:statusBarColor">@color/mujoco_bg</item>
        <item name="android:navigationBarColor">@color/mujoco_bg</item>
        <item name="android:windowBackground">@color/mujoco_bg</item>
        <item name="android:windowLightStatusBar">false</item>
    </style>

    <style name="AppTheme.NoActionBarLaunch" parent="Theme.SplashScreen">
        <item name="android:background">@color/mujoco_bg</item>
        <item name="android:statusBarColor">@color/mujoco_bg</item>
        <item name="android:navigationBarColor">@color/mujoco_bg</item>
        <item name="windowSplashScreenBackground">@color/mujoco_bg</item>
    </style>
</resources>
`;
  const stylesFile = join(RES, 'values', 'styles.xml');
  report(stylesFile, writeIfChanged(stylesFile, styles));
}

/** Sets (or replaces) a single XML attribute on the first matching opening tag. */
function setAttribute(xml, tag, attr, value) {
  const tagRe = new RegExp(`<${tag}(\\s[^>]*?)?(/?)>`, 's');
  const match = xml.match(tagRe);
  if (!match) throw new Error(`<${tag}> not found in AndroidManifest.xml`);
  const attrs = match[1] ?? '';
  const attrRe = new RegExp(`(\\s)${attr}\\s*=\\s*"[^"]*"`);
  const nextAttrs = attrRe.test(attrs)
    ? attrs.replace(attrRe, `$1${attr}="${value}"`)
    : `${attrs}\n        ${attr}="${value}"`;
  return xml.replace(tagRe, `<${tag}${nextAttrs}${match[2]}>`);
}

function configureManifest() {
  const file = join(MAIN, 'AndroidManifest.xml');
  if (!existsSync(file)) throw new Error(`Missing ${file}; run "npx cap add android" first.`);
  let xml = readFileSync(file, 'utf8');

  xml = setAttribute(xml, 'application', 'android:usesCleartextTraffic', 'false');
  xml = setAttribute(xml, 'application', 'android:resizeableActivity', 'true');
  xml = setAttribute(xml, 'application', 'android:allowBackup', 'false');

  // Drop every <uses-permission> that is not explicitly allowed, then make sure allowed ones exist once.
  xml = xml.replace(/[ \t]*<uses-permission\b[^>]*?android:name="([^"]+)"[^>]*?\/>[ \t]*\r?\n?/g, (whole, name) =>
    ALLOWED_PERMISSIONS.has(name) ? whole : '',
  );
  for (const permission of ALLOWED_PERMISSIONS) {
    if (!xml.includes(`android:name="${permission}"`)) {
      xml = xml.replace('</manifest>', `    <uses-permission android:name="${permission}" />\n</manifest>`);
    }
  }
  report(file, writeIfChanged(file, xml));
}

function configureIcons() {
  const full = join(ROOT, ICON_SOURCE);
  if (!existsSync(full)) {
    log(`${ICON_SOURCE} not found; keeping Capacitor default launcher icons`);
    return;
  }
  const bytes = readFileSync(full);
  if (!bytes.subarray(0, 4).equals(PNG_SIGNATURE)) {
    log(`${ICON_SOURCE} is not a valid PNG (bad magic bytes); keeping Capacitor default launcher icons`);
    return;
  }
  log(`using launcher icon source ${ICON_SOURCE}`);
  let changed = 0;
  for (const density of MIPMAP_DENSITIES) {
    for (const name of ['ic_launcher.png', 'ic_launcher_round.png', 'ic_launcher_foreground.png']) {
      if (writeIfChanged(join(RES, `mipmap-${density}`, name), bytes)) changed += 1;
    }
  }
  // Inset the foreground so full-bleed artwork survives the adaptive-icon mask.
  const adaptive = `<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@color/ic_launcher_background"/>
    <foreground>
        <inset android:drawable="@mipmap/ic_launcher_foreground" android:inset="16%"/>
    </foreground>
</adaptive-icon>
`;
  for (const name of ['ic_launcher.xml', 'ic_launcher_round.xml']) {
    if (writeIfChanged(join(RES, 'mipmap-anydpi-v26', name), adaptive)) changed += 1;
  }
  log(`${changed} icon file(s) written`);
}

function main() {
  if (!existsSync(MAIN)) {
    console.error('[configure-android] android/ project not found. Run "npx cap add android" first.');
    process.exit(1);
  }
  configureStrings();
  configureTheme();
  configureManifest();
  configureIcons();
  log('done');
}

main();
