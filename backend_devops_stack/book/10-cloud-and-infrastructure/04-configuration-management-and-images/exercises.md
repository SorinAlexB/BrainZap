# Exercises: 10.4 Configuration management and machine images

1. **Easy: idempotent role.** Write an Ansible role that installs and configures the orders worker as a systemd service, run it twice, and confirm the second run reports no changes.
2. **Medium: test it.** Add Molecule tests and ansible-lint to CI for the role.
3. **Medium: bake an image.** Build a Packer image using the role, scan it with Trivy, tag it with the commit, and launch an instance that gets its secrets at boot.
4. **Hard: roll and roll back.** Deploy the image to an autoscaling group with a rolling instance refresh, then roll back to the previous image and measure how long each takes.
