// Quick look at a calibrated 3D stack of stratified epithelium, before any segmentation.
//
// Makes: (1) a maximum projection, (2) an XZ cross-section with isotropic pixels,
// (3) a CSV with the mean intensity of every channel at every depth.
//
// Fiji: Plugins > Macros > Run...   Headless:
//   ImageJ-linux64 --headless -macro quick_look.ijm "stack.tif,output_folder"

arg = getArgument();
if (arg == "") {
    path = File.openDialog("Choose a z-stack");
    out = getDirectory("Choose an output folder");
} else {
    parts = split(arg, ",");
    path = parts[0];
    out = parts[1];
}
if (!endsWith(out, "/")) out = out + "/";
File.makeDirectory(out);

setBatchMode(true);
open(path);
id = getImageID();
name = File.getNameWithoutExtension(path);
getDimensions(width, height, channels, slices, frames);
getVoxelSize(dx, dy, dz, unit);
if (frames > 1) exit("Expected one time point.");
if (startsWith(unit, "pixel")) exit("The stack has no calibration: set it in Image > Properties.");

// 1. Mean intensity against depth, one column per channel
csv = "depth_um";
for (c = 1; c <= channels; c++) csv = csv + ",mean_ch" + c;
csv = csv + "\n";
for (z = 1; z <= slices; z++) {
    csv = csv + d2s((z - 1) * dz, 3);
    for (c = 1; c <= channels; c++) {
        Stack.setPosition(c, z, 1);
        getStatistics(area, mean);
        csv = csv + "," + d2s(mean, 4);
    }
    csv = csv + "\n";
}
File.saveString(csv, out + name + "_depth_profile.csv");

// 2. Maximum projection
run("Z Project...", "projection=[Max Intensity]");
saveAs("Tiff", out + name + "_max_xy.tif");
close();

// 3. Cross-section through the middle row (Reslice interpolates z to square pixels)
selectImage(id);
makeLine(0, height / 2, width, height / 2);
run("Reslice [/]...", "output=" + dz + " slice_count=1");
saveAs("Tiff", out + name + "_xz.tif");
close();
setBatchMode(false);
print("Saved to " + out);
