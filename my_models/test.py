import tifffile as tff
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

path = "/Users/williamleonheart/Documents/vesuvio/data/vesuvius-challenge-surface-detection/train_images"
img_name = "2290837.tif"
current_entitiy = path + "/" + img_name

data = tff.imread(current_entitiy)

fig, ax = plt.subplots()
plt.subplots_adjust(bottom=0.25)

# Display the first slice initially
img_display = ax.imshow(data[0, :, :], cmap='gray')
ax.set_title("Use the slider to change slices")

# Create the slider axes and the slider itself
ax_slider = plt.axes([0.2, 0.1, 0.6, 0.03])
slider = Slider(ax_slider, 'Slice', 0, data.shape[0]-1, valinit=0, valfmt='%d')

def update(val):
    idx = int(slider.val)
    img_display.set_data(data[idx, :, :])
    fig.canvas.draw_idle()

slider.on_changed(update)
plt.show()